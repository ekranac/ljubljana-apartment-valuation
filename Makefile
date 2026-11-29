.PHONY: all setup clean-data notebook requirements

# Full pipeline: raw ETN ZIPs -> cleaned data, charts, validation, index.html
all: setup
	uv run etn all

setup:
	uv sync

clean-data: setup
	uv run etn clean

# Re-execute the analysis notebook in place (about 3 minutes)
notebook: setup
	uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 analysis/analiza.ipynb

requirements:
	uv export --no-hashes --no-dev --no-emit-project -o requirements.txt
