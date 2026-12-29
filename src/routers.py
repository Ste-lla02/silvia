import os
import re
import shutil
import threading
import zipfile

from fastapi import APIRouter

from src.core.core_functions import Processor
from src.models import Request, Response, SingleResponse
from src.mongodb import MongoInterface, RESULT_PREFIX
from src.utils.configuration import Configuration

router = APIRouter()
# address of the MongoDB Service: set when the service starts (see api_main.py)
router.mongodb_address = '127.0.0.1'
router.mongodb_port = 1812

# full: the whole pipeline; build: preprocessing, segmentation and filtering;
# fusion and analysis: the corresponding stage, on an experiment already built;
# clean: removal of the working files of the experiment
OPERATIONS = ('full', 'build', 'fusion', 'analysis', 'clean')

_locks = dict()
_locks_guard = threading.Lock()


def experiment_lock(folder: str) -> threading.Lock:
    """One lock per experiment folder: two requests never work on the same files at once."""
    with _locks_guard:
        return _locks.setdefault(os.path.abspath(folder), threading.Lock())


def pack_results(folder: str, name: str, excluded: list) -> str:
    """Zips the results of an experiment: every file of its folder except the
    inputs and the internal dumps. Returns the path of the archive, None if empty."""
    archive = os.path.join(folder, RESULT_PREFIX + re.sub(r'[^A-Za-z0-9_.-]+', '_', name) + '_results.zip')
    count = 0
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
        for subfolder in sorted(os.listdir(folder)):
            path = os.path.join(folder, subfolder)
            if subfolder in excluded or not os.path.isdir(path):
                continue
            for root, _, filenames in os.walk(path):
                for filename in sorted(filenames):
                    full = os.path.join(root, filename)
                    zf.write(full, os.path.relpath(full, folder))
                    count += 1
    return archive if count else None


def clean(folder: str, configuration):
    """Removes the working files of an experiment: images and results when
    clean_images is set, internal dumps when clean_pickles is set."""
    images = configuration.get('clean_images')
    pickles = configuration.get('clean_pickles')
    if images and pickles:
        shutil.rmtree(folder, ignore_errors=True)
        return
    keys = []
    if images:
        keys += ['imagefolder', 'croppedfolder', 'splittedfolder', 'maskfolder', 'fusionfolder', 'analysisfolder']
    if pickles:
        keys += ['picklefolder', 'picklefusionfolder']
    for key in keys:
        shutil.rmtree(os.path.join(folder, configuration.get(key)), ignore_errors=True)


def run_analysis(analysis) -> SingleResponse:
    """Runs one operation on an experiment: input files from the MongoDB Service, results back to it."""
    name = analysis.experimentname
    retval = SingleResponse(name, False, '', list())
    try:
        operation = analysis.operation.strip().lower()
        if operation not in OPERATIONS:
            raise ValueError(f"unknown operation '{analysis.operation}': use one of " + ', '.join(OPERATIONS))
        configuration = Configuration(analysis.configuration)
        mongo_client = MongoInterface(router.mongodb_address, router.mongodb_port)
        # every experiment works in a folder of its own, kept between the operations
        folder = os.path.join(configuration.get('basefolder'), re.sub(r'[^A-Za-z0-9_-]+', '_', name))
        with experiment_lock(folder):
            if operation == 'clean':
                clean(folder, configuration)
                retval.response = True
                retval.errormessage = 'no error'
                return retval
            if operation == 'full':
                shutil.rmtree(folder, ignore_errors=True)
            if operation in ('full', 'build'):
                inputs = os.path.join(folder, configuration.get('imagefolder'))
                shutil.rmtree(inputs, ignore_errors=True)
                mongo_client.read(name, inputs, analysis.files)
            processor = Processor(configuration, folder)
            if operation in ('fusion', 'analysis') and not processor.images.processed_images():
                raise ValueError(f"experiment '{name}' has not been built yet: run the build operation first")
            getattr(processor, 'full_process' if operation == 'full' else operation)()
            excluded = [configuration.get(key) for key in ('imagefolder', 'picklefolder', 'picklefusionfolder')]
            archive = pack_results(folder, name, excluded)
            if archive is None:
                raise ValueError('the operation produced no result')
            stored = mongo_client.write(name, archive)
            retval.files.append(stored)
            retval.response = stored.result
            messages = [f'{image}: {error}' for image, error in processor.errors.items()]
            if not stored.result:
                messages.insert(0, f'the results could not be stored in the MongoDB Service: they are in {folder}')
            retval.errormessage = '; '.join(messages) if messages else 'no error'
            # after the whole pipeline nothing is left on disk, unless asked or the storage failed
            if operation == 'full' and stored.result and not configuration.get('keep_workfolder'):
                shutil.rmtree(folder, ignore_errors=True)
    except Exception as e:
        print(f'{name}: {e}')
        retval.errormessage = str(e) or type(e).__name__
    return retval


@router.get("/health")
def health() -> dict:
    return {"success": True}


@router.post("/execute")
def create_item(item: Request):
    # a plain (non async) endpoint: the long-running analysis is executed in a worker thread
    response = Response(list())
    for analysis in item.analyses:
        response.reponses.append(run_analysis(analysis).dict())
    return response.dict()
