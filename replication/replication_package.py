import os
import sys
import requests
import json

# usage: python replication_package.py [silvia_host] [silvia_port] [input_file] [operation]
if __name__ == '__main__':
    args = sys.argv[1:]
    silvia_host = args[0] if len(args) > 0 else '127.0.0.1'
    silvia_port = int(args[1]) if len(args) > 1 else 1814
    input_file_name = args[2] if len(args) > 2 else 'input.json'
    url = f'http://{silvia_host}:{silvia_port}/execute'
    # the input file is looked for beside this script, wherever the script is started from
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), input_file_name)
    with open(file_path, 'r') as file:
        data = json.load(file)
    if len(args) > 3:
        # full (default), build, fusion, analysis or clean
        for analysis in data['analyses']:
            analysis['operation'] = args[3]
    # the segmentation takes minutes for each image on a CPU: no timeout
    response = requests.post(url, json=data)
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))
