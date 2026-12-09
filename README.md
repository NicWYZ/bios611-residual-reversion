# Do the residuals of a PCA factor model of S&P 500 stocks mean-revert?

BIOS 611 final project. Each day a five-factor PCA model is fitted to the past year of
returns of the S&P 500's members, and each stock's next-day return is split into a factor
part and a residual. The report asks whether the running sum of those residuals reverts to
a mean, and whether a rule that trades against it earns anything before and after costs.

## Build

Docker is the only requirement. From the repository's root:

```sh
docker build -t bios611-resrev .
docker run --rm -v "$PWD":/work -w /work bios611-resrev make report
```

The second command downloads index membership and sectors from Wikipedia and daily prices
from Yahoo Finance, computes everything and writes `report/report.html`, one
self-contained file. A built copy is committed so the report can be read without building. It takes about five minutes. Yahoo sometimes throttles downloads; if
the data step stops with a message saying so, wait a few minutes and run it again.

## Targets

- `make report` (the default): `report/report.html`
- `make figures`: the four figures in `figures/` and their numbers in `results/`
- `make data`: membership, sectors, prices and the daily universe under `data/`
- `make clean`: removes everything derived except the downloaded data

## Layout

- `configs/course.yaml`: every parameter
- `src/residarb/`: the factor model, signals, trading rules and data code
- `scripts/`: one script per step and per figure
- `report/`: the report template and its stylesheet

## Data limitation

Yahoo serves almost no stock that has stopped trading, so the sample holds the index's
survivors and its former members that still trade.
