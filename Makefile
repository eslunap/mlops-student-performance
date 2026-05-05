install:
	pip install --upgrade pip
	pip install -r requirements.txt

lint:
	flake8 src --max-line-length=100

test:
	pytest src/test_train.py

train:
	python src/train.py