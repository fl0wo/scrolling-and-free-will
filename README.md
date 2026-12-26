# What Scrolling Does to Free Will: analysis code

By Florian Sabani. This code rebuilds every number and data figure from the analysis in "What Scrolling Does to Free Will: Short Videos, the Brain, and the Heart in Islam".

**Read the paper (PDF):** [English](pdf/what-scrolling-does-to-free-will-EN.pdf) · [Italiano](pdf/what-scrolling-does-to-free-will-IT.pdf)

It reanalyzes two public datasets, runs two models of habit, and simulates a proposed experiment to see how many people it would need. **The experiment itself has not been run with people.**

```sh
./run_all.sh            # downloads the data into data/ and rebuilds everything
./run_all.sh DATA_DIR   # the same, with the data kept somewhere else
```

You need Python 3.12 or newer, about 6 GB of free space, and a few minutes after the download (1.2 GB). The script makes its own environment in `.venv/` and never touches your other Python packages. Numbers and figures go to `output/`, or to `../paper/` if that folder exists.

| File | What it does |
|---|---|
| `get_data.py` | Downloads the two public datasets and checks them against known checksums |
| `feed.py` | Swipe logs: quick rejections, exits, how active the users are, tapped or fed, faster or blinder |
| `pause.py` | The app study: the experiment, the field data, repeated log entries, the survey |
| `models.py` | The two models, "harder" and "locked" |
| `experiment.py` | Simulates the proposed experiment, including questions that merely nag, to see what its two tests can tell apart |
| `figures.py` | Figures 2 and 3. Figure 1 is a drawing and has no code here |
| `macros.py` | Writes the results as LaTeX macros into `numbers.tex` |
| `common.py` | Shared helpers, including the checks against published figures |
| `results/` | The results as JSON |

## Checks built in

The code stops if it can't reproduce figures that the data's own authors published: the numbers of users and interactions in the swipe logs, the numbers of people in the app study, how often they tried to open their apps, how often they turned back, and the differences between the conditions of the experiment. All intervals but two resample people, not rows; section S3 of the supplement names the two.

## The data

- **KuaiRand** (Gao et al. 2022, [doi:10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624)), from [Zenodo](https://zenodo.org/records/10439422). The license file inside the download says CC BY-SA 4.0.
- **one sec** (Grüning, Riedel, and Lorenz-Spreen 2023, [doi:10.1073/pnas.2213114120](https://doi.org/10.1073/pnas.2213114120)), from [OSF](https://osf.io/p4wy6). The page states no license, so don't pass the files on.

Neither dataset is included here.

## License

The code is under the MIT license. It does not cover the paper in `pdf/`, which is © Florian Sabani. The datasets keep their own terms.
