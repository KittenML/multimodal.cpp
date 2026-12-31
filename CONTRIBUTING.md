# Contributing

Use the preset for your platform. Run `ctest --preset cpu` for the core tests
and run the relevant model goldens on each device affected by your change.

To add a model, copy `models/_template`, register it in the build, and supply a
pack conversion recipe and golden fixtures. See the [plugin contract](models/README.md).

For performance changes, use [inferencekit](https://github.com/KittenML/inferencekit)
against a pinned, tuned baseline. Include the fixture set, resolved settings,
quality verdict, and timings for all tested variants, including quality failures.

## Check a release

Before publishing, install each platform package from the draft release on a matching machine and run:

```sh
python3 tools/check_release.py ~/.local/bin/multimodal --delete-weights
```

It makes a real request for every model, precision and device that the package offers there, then the hard inputs: silence, noise, recordings of 90 seconds and over an hour, long texts, a live session, two models at once and a busy CPU. It checks each output, writes `release-check/report.md` with the time and peak memory of each request, and exits 1 if anything failed.

`--plan` lists the requests and download sizes, `--models` and `--cases` narrow a run, `--resume` continues a stopped one, and `--baseline old/results.jsonl` compares times with the previous release on the same machine. It needs Python 3.9 and no packages. Memory is measured on Linux only.
