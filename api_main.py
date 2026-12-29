import os
import sys

import uvicorn
from fastapi import FastAPI

from src.routers import router


def main(applicationport, mongodb_ipaddress, mongodb_port, host):
    app = FastAPI(title='SILVIA')
    app.include_router(router)
    # address of the MongoDB Service holding the files of the experiments
    router.mongodb_address = mongodb_ipaddress
    router.mongodb_port = mongodb_port
    uvicorn.run(app, host=host, port=applicationport)


# usage: python api_main.py [port] [mongodb_service_address] [mongodb_service_port]
# Missing arguments are taken from the environment variables SILVIA_PORT, MONGODB_ADDRESS
# and MONGODB_PORT, then from the defaults below. SILVIA_HOST is the address to listen on.
if __name__ == "__main__":
    args = sys.argv[1:]
    port = int(args[0]) if len(args) > 0 else int(os.getenv('SILVIA_PORT', 1814))
    mongoip = args[1] if len(args) > 1 else os.getenv('MONGODB_ADDRESS', '127.0.0.1')
    mongoport = int(args[2]) if len(args) > 2 else int(os.getenv('MONGODB_PORT', 1812))
    host = os.getenv('SILVIA_HOST', '127.0.0.1')
    main(port, mongoip, mongoport, host)
