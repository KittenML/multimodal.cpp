# Contributing

Use the preset for your platform. Run `ctest --preset cpu` for the core tests
and run the relevant model goldens on each device affected by your change.

To add a model, copy `models/_template`, register it in the build, and supply a
pack conversion recipe and golden fixtures. See the [plugin contract](models/README.md).

For performance changes, use [inferencekit](https://github.com/KittenML/inferencekit)
against a pinned, tuned baseline. Include the fixture set, resolved settings,
quality verdict, and timings for all tested variants, including quality failures.
