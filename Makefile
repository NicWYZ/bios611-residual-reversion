.PHONY: report data figures clean

P := data/processed/yfinance
D := data/derived
CFG := configs/course.yaml
FIGS := figures/fig1_spectrum.png figures/fig2_clusters.png \
        figures/fig3_halflife.png figures/fig4_returns.png
JSON := results/data.json results/panel.json \
        results/fig1.json results/fig2.json results/fig3.json results/fig4.json

report: report/report.html

data: $(P)/universe.parquet

figures: $(FIGS)

report/report.html: scripts/build_report.py report/report.md.in report/style.css $(FIGS) $(JSON)
	python scripts/build_report.py

$(P)/universe.parquet: scripts/make_data.py src/residarb/coursedata.py $(CFG)
	python scripts/make_data.py

$(P)/membership.parquet $(P)/sectors.parquet $(P)/data.json: $(P)/universe.parquet

results/data.json: $(P)/data.json
	mkdir -p results && cp $< $@

$(D)/panel.npz: scripts/make_residuals.py $(P)/universe.parquet $(P)/membership.parquet $(CFG) \
		src/residarb/factors.py src/residarb/pipeline.py
	python scripts/make_residuals.py

results/panel.json: $(D)/panel.npz

$(D)/signals.npz: scripts/make_signals.py $(D)/panel.npz $(CFG) src/residarb/ou.py
	python scripts/make_signals.py

$(D)/book.npz: scripts/make_book.py $(D)/signals.npz $(CFG) src/residarb/book.py
	python scripts/make_book.py

figures/fig1_spectrum.png: scripts/fig1_spectrum.py $(D)/panel.npz src/residarb/figstyle.py
	python scripts/fig1_spectrum.py

figures/fig2_clusters.png: scripts/fig2_clusters.py $(D)/panel.npz $(P)/sectors.parquet \
		src/residarb/figstyle.py
	python scripts/fig2_clusters.py

figures/fig3_halflife.png: scripts/fig3_halflife.py $(D)/signals.npz src/residarb/nulls.py \
		src/residarb/figstyle.py
	python scripts/fig3_halflife.py

figures/fig4_returns.png: scripts/fig4_returns.py $(D)/book.npz src/residarb/perf.py \
		src/residarb/figstyle.py
	python scripts/fig4_returns.py

results/fig1.json: figures/fig1_spectrum.png
results/fig2.json: figures/fig2_clusters.png
results/fig3.json: figures/fig3_halflife.png
results/fig4.json: figures/fig4_returns.png

clean:
	rm -rf $(D) results report/report.md report/report.html figures/*.png
