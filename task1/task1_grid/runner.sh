docker build --tag task1grid .
docker run --rm -v "$( cd "$( dirname "$0" )" && pwd )":/results task1grid
