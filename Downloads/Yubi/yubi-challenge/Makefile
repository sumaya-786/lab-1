.PHONY: run test demo docker clean

# One command: build the container, run the tests, then the 3000-call demo.
run: docker
	docker run --rm voiceguard

docker:
	docker build -t voiceguard .

# Without Docker (Python 3.11):
test:
	python -m pytest

demo:
	PYTHONPATH=src python -m voiceguard run --calls 3000 --seed 7 --split holdout --out out

clean:
	rm -rf out .pytest_cache .hypothesis
