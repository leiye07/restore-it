.PHONY: setup test init doctor ready
setup:
	python -m pip install -e .
test:
	python -m unittest discover -s tests -v
init:
	image-lab init
doctor:
	image-lab doctor
ready:
	image-lab audit --require-ready
