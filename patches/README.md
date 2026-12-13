# Managed Unsloth patches

Patches the WebUI's "Unsloth 版本" page applies every time it builds an A/B
slot, so local fixes survive an update to a newer upstream commit.

```
patches/
├── unsloth/        # applied to https://github.com/unslothai/unsloth
└── unsloth_zoo/    # applied to https://github.com/unslothai/unsloth-zoo
```

- Files must end in `.patch` and are applied in filename order
  (`0001-….patch`, `0002-….patch`, …) with `git apply`, from the root of that
  repository.
- A patch that no longer applies but applies in reverse is treated as already
  included upstream and skipped. Once that shows up on the page, delete the file.
- A patch that applies neither way aborts the update; the active slot stays as
  it was and the page names the patch and the commit it failed on.
- Adding, changing or removing a patch makes the page offer an update even when
  upstream has not moved, and the next update rebuilds with the new set.

To write one, edit a checkout of the upstream repository and save
`git diff > patches/<component>/000N-short-name.patch`. The slot checkouts under
`webui-data/unsloth_slots/<A|B>/src/<component>/` are disposable and already
have the current patches applied, so diff against a clean clone instead.

This is separate from `work/patches/`, which repairs Unsloth's generated
compile cache at training start and does not touch upstream source.
