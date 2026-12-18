# Agent guide

Read [docs/validation.md](docs/validation.md) for what has been measured and [docs/coverage.md](docs/coverage.md) for what is
supported.

## Vita3K

- Run `python tools/replay_vita3k.py`. It needs no `--exe`. Do not pass `--any-build` unless the owner asks for it.
- Use only the official Vita3K build pinned in [ge-gxm's `tools/vita3k.py`](tools/vita3k.py) (build 4691,
  `8041ef142`). That script downloads and verifies it. Never use another Vita3K found on the machine, modified or
  not: results are only comparable between runs of the same build, and contributors can only repeat those from an
  official one.
- Report host, Vita3K and physical-Vita results separately, and name the Vita3K build.
- To move to a newer Vita3K, change the pin in ge-gxm and measure its documented results again. Do not do it in passing.

## Physical Vita

- Optional, through [ge-vita-companion](https://github.com/mrfiskare/ge-vita-companion); read its `docs/integration.md` first.
  Vita3K accepts things a console refuses, so check GXM changes on a console when one is available.

## Committing

- Never commit build output, device logs, game data, recordings, device addresses or personal paths.
- Never change an expected result to make a test pass.
