# NeuroMFA · A structural view of emergence in large language models

NeuroMFA (Neuron-based Multifractal Analysis) uses a model’s weights to study self-organization during training. How closely does its internal structure track the emergence of new abilities?

[Project](https://neuromfa.vercel.app/) · [LLM emergence explained](https://neuromfa.vercel.app/llm-emergence/) · [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6158e152498f8d8b83d14388a7ec1963-Abstract-Conference.html) · [OpenReview](https://openreview.net/forum?id=nt8gBX58Kh) · [arXiv](https://arxiv.org/abs/2402.09099) · [Python example](#try-equation-12) · [Citation](#citation)

**Explore the data.** In Pythia-1B, between steps 3,000 and 53,000, the structural index rose from 0.23 to 0.72. SciQ accuracy rose from 71% to 84%, while WSC accuracy was 37% at both endpoints. [Compare eight tasks across ten checkpoints](https://neuromfa.vercel.app/#explore) or download the [CSV](website/pythia.csv). The [JSON](website/pythia.json) includes source notes for Appendix D.2, Tables 7 and 8. The [website](website/) is a standalone static site.

[![Pythia-1B from step 3,000 to 53,000. E and SciQ rose while WSC ended at the same accuracy.](website/assets/results.svg)](https://neuromfa.vercel.app/#explore)

## What does NeuroMFA measure?

At each checkpoint, we represent neurons as nodes and connections as weighted edges. Stronger connections place neurons closer together. We count how many neighbors a neuron reaches as the radius grows. The multifractal spectrum summarizes how these growth patterns vary across the network.

The [paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/6158e152498f8d8b83d14388a7ec1963-Paper-Conference.pdf) relates two features of this spectrum to self-organization. Its **width** $w$ describes the heterogeneity of local patterns. Its **peak location** $\alpha_0$ is the value of $\alpha$ where $f(\alpha)$ is highest. The paper interprets a shift to a lower peak location as increased regularity.

Equation (12) combines the two features into a structural proxy called the *degree of emergence*, relative to the initial checkpoint.

$$
E(t) = \frac{w(t)}{w(0)} \log\!\left(\frac{\alpha_0(0)}{\alpha_0(t)}\right)
$$

Figure 5 tracks spectra in Pythia models from 14M to 2.8B parameters. Figure 6 compares $E(t)$ with LAMBADA and PIQA accuracy for three model sizes. The score uses only structural summaries. A correlation with accuracy leaves open whether a specific computational mechanism caused the improvement or whether an ability appeared abruptly.

## Try Equation (12)

Run this example with Python 3.8 or newer. It uses only the standard library and downloads no weights.

```bash
git clone https://github.com/joshuaxiao98/Neuron_MFA_LLM.git
cd Neuron_MFA_LLM
python3 examples/degree_example.py
```

[The example](examples/degree_example.py) starts with **invented spectrum summaries** so you can check the calculation by hand. These values illustrate the equation only.

| Change from baseline | Peak location | Width | $E(t)$ |
| --- | ---: | ---: | ---: |
| Baseline | 1.0 | 0.4 | 0.000000 |
| Width doubles | 1.0 | 0.8 | 0.000000 |
| Peak shifts left | 0.8 | 0.4 | 0.223144 |
| Both changes | 0.8 | 0.8 | 0.446287 |

Doubling the width alone leaves the score at zero because $\log(1)=0$. After the peak moves to 0.8, doubling the width doubles the score. This is one reason to inspect both components alongside $E(t)$.

## Working with Pythia checkpoints

The repository includes research code for sampling weights, estimating spectra and comparing results with task scores. **Check the differences below before using the pipeline to reproduce published figures.**

| Component | Paper | Current Python implementation |
| --- | --- | --- |
| Distance | Equation (1) minimizes the sum of edge distances plus a path-length penalty over paths. | [Preprocessing](data_processing/data_preprocessing.py) groups reciprocal absolute edge weights by source neuron. The analysis uses these direct distances and omits the path search and penalty. |
| Sampling | Section 4 reports ten samples with 64 nodes per layer. Appendix B, Table 2 lists other settings. | [Configuration](config.py) sets the base sample size to 32. [Extraction](data_processing/network_extraction.py) expands this for certain projections and uses ten sample indices in the CLI. |
| Structural score | Equation (12) compares each checkpoint with initialization. | [Analysis](analysis/multifractal.py) averages peak locations and widths over retained samples at each step. [Scoring](analysis/emergence.py) applies Equation (12) to those means using the first row as the baseline. |

### Environment and workflow

From the repository root on Linux or macOS, create an isolated environment for the research code.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
```

The example above needs none of these packages. The [CLI](main.py) imports PyTorch and Transformers even for help. Invoking it without a stage selects `all`, which can download many Pythia checkpoints.

| Stage | What it reads and writes |
| --- | --- |
| `extract` | Loads EleutherAI Pythia revisions into `./cache/` and writes sampled edges to `./data/models/sample_<n>/`. |
| `preprocess` | Converts the edges to per-neuron distance lists in `./data/networks/sample_<n>/`. |
| `analyze` | Reads trusted local pickle files from `sample_10`, caches mass exponents and stores mean peak locations and widths under `./results/emergence/npy_stored/`, and writes `./results/emergence/E_<model>.npy`. |
| `visualize` | Writes spectra in `./results/figures/` and comparison plots in `./results/emergence/figures_metrics/`, `figures_radar/` and `figures_size/`. |

For example, **if you already have all ten preprocessed samples for every configured checkpoint** of Pythia-70M in `./data/networks/sample_10/pythia-70m-deduped/`, run the analysis stage alone.

```bash
python main.py --stage analyze --models pythia-70m-deduped --threshold 150 --filter_mode 0
```

### Checks before a full run

- **Model selection.** The CLI defaults to names containing `deduped`. Extraction indexes architecture settings by position in the selected list. Align `FEATURE_NUMS`, `BLOCK_NUMS` and `LAYER_SAMPLES` with that list before extracting a subset. The default filtered list also needs this check.
- **Samples and paths.** Set `--sample_num 10` for both extraction and preprocessing to match the analysis directory. The default of 5 selects the directory suffix, while analysis expects sample indices 0–9. The stage paths above are relative to the working directory. The separate `./neuromfa/` folders created by `config.py` are unused by these stages.
- **Caching and filters.** The default distance threshold is 150. Filter mode 0 keeps all spectra. See [the filter conditions](analysis/multifractal.py) for modes 1–3. Check for stale cached mass exponents after changing inputs. The CLI parses `--skip_existing` but does not use it. The score filename omits the threshold and filter mode, so archive results between runs.
- **Task comparisons.** The default `--metrics` are `lambada_openai piqa arc_easy arc_challenge`. Supply zero-shot evaluation JSON files under `./pythia/evals/pythia-v1/` as expected by [the score loader](utils/io_utils.py). Check the [plot labels](visualization/spectrum_plots.py) against the actual checkpoint steps. The built-in label list differs from `TRAINING_STEPS`.
- **Pythia-31M.** Verify the last step before using this model. Extraction and analysis use 140,000 while preprocessing iterates over the configured steps ending at 143,000.
- **Size comparisons.** Use one model at a time for task plots. The size plot in [main.py](main.py) for three or more models tries to parse fractional sizes such as `1.4b` as integers and can label billions as millions. Check size labels separately.

### Optional node-level analysis

[Node Fractal Dimension (NFD)](analysis/node_fractal_dimension.py) describes how a single neuron's neighborhood grows. With the corresponding preprocessed sample available, run this from the repository root.

```python
from analysis.node_fractal_dimension import calculate_and_save_nfd, visualize_nfd_distribution

model = "pythia-70m-deduped"
calculate_and_save_nfd(model, step=1000, sample_idx=0, sample_num=10)
visualize_nfd_distribution(model, step=1000, sample_idx=0)
```

The module writes CSVs and figures under `./results/nfd/<model>/`. Use `process_all_networks(model, sample_num=10)` for a batch, `analyze_nfd_evolution(model)` for a trajectory and `compare_nfd_across_models(models, step=1000)` for comparisons under `./results/nfd/comparisons/`.

## Preview the project website

From the repository root, serve [website/](website/) as the web root. No build step is needed.

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory website
```

Open [the local homepage](http://127.0.0.1:8000/) or [the article](http://127.0.0.1:8000/llm-emergence/). The interactive illustration counts one-hop neighbors at a chosen graph distance using synthetic weights. The data explorer displays the published table values, including rounding. The site includes Figure 4 from the paper and subsets of [Source Sans 3](website/assets/sourcesans3-OFL.txt) and [Source Serif 4](website/assets/sourceserif4-OFL.txt) under the SIL Open Font License.

## Citation

Please cite the ICLR 2025 paper when using NeuroMFA. The [first preprint](https://arxiv.org/abs/2402.09099v1) appeared under the title *Exploring Neuron Interactions and Emergence in LLMs: From the Multifractal Analysis Perspective*. The published title and author list are also in [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{xiao2025neuromfa,
  title     = {Neuron-based Multifractal Analysis of Neuron Interaction Dynamics in Large Models},
  author    = {Xiongye Xiao and Heng Ping and Chenyu Zhou and Defu Cao and Yaxing Li and Yi-Zhuo Zhou and Shixuan Li and Nikos Kanakaris and Paul Bogdan},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year      = {2025},
  url       = {https://openreview.net/forum?id=nt8gBX58Kh}
}
```

## License

This project is licensed under the MIT License.
