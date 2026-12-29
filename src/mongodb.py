import os
import zipfile

import requests

from src.models import FileResponse

# prefix of the archives SILVIA stores: they are results, never inputs of an analysis
RESULT_PREFIX = 'SILVIA_'


class MongoInterface:
    """Client of the MongoDB Service holding the files of the experiments."""

    def __init__(self, iip, pport, timeout=300):
        self.url = 'http://' + str(iip) + ':' + str(pport) + '/matforpat'
        self.timeout = timeout

    def list(self, name: str) -> list:
        """Names of the files stored for the experiment."""
        try:
            resp = requests.get(self.url + '/files', params={'configuration_name': name}, timeout=self.timeout)
        except requests.RequestException as e:
            raise RuntimeError(f'the MongoDB Service is not reachable at {self.url}: {e}') from e
        if resp.status_code == 404:
            raise ValueError(f"experiment '{name}' is not in the MongoDB Service")
        resp.raise_for_status()
        return [item['filename'] for item in resp.json()['files']]

    def read(self, name: str, destination: str, files=None) -> list:
        """Downloads the input files of the experiment into the destination folder.

        ``files`` restricts the download to the listed archives (only the file name
        counts, any folder is ignored); by default every file is taken, except the
        results previously stored by SILVIA. Returns the names of the files used.
        """
        stored = self.list(name)
        if files:
            wanted = [os.path.basename(f.replace('\\', '/')) for f in files]
            missing = [f for f in wanted if f not in stored]
            if missing:
                raise ValueError(f"files not stored for experiment '{name}': " + ', '.join(missing))
        else:
            wanted = [f for f in stored if not f.startswith(RESULT_PREFIX)]
        if not wanted:
            raise ValueError(f"experiment '{name}' has no input files")
        params = [('configuration_name', name)] + [('filename', f) for f in wanted]
        resp = requests.get(self.url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        os.makedirs(destination, exist_ok=True)
        archive = os.path.join(destination, 'download.zip')
        with open(archive, 'wb') as handler:
            handler.write(resp.content)
        root = os.path.realpath(destination)
        with zipfile.ZipFile(archive, 'r') as zf:
            for member in zf.namelist():
                target = os.path.realpath(os.path.join(destination, member))
                if not target.startswith(root + os.sep):
                    raise ValueError(f'unsafe file name in the archive: {member}')
            zf.extractall(destination)
        os.remove(archive)
        return wanted

    def write(self, name: str, binaryfilename: str) -> FileResponse:
        """Stores a file among those of the experiment."""
        retval = FileResponse(os.path.basename(binaryfilename), False)
        try:
            with open(binaryfilename, 'rb') as handler:
                files = {"file": (os.path.basename(binaryfilename), handler, "application/zip")}
                resp = requests.post(self.url, params={'configuration_name': name}, files=files, timeout=self.timeout)
            retval.result = bool(resp.json()['success'])
        except Exception as e:
            print(f'{binaryfilename}: not stored, {e}')
        return retval
