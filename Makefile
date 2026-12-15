.PHONY: all data figures clean

all: figures

data:
	uv run python scripts/fetch_data.py

figures: data
	uv run python scripts/make_bbh_figures.py
	uv run python scripts/make_ccsn_figure.py

clean:
	rm -rf figures
