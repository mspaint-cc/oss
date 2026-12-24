# oss

mspaint's open-source monorepo.

| Project | Target | What it is |
| --- | --- | --- |
| [libctensor](projects/libctensor) | `ctensor` | The fp32 tensor operations inference needs, on the CPU, HIP, CUDA and Metal |
| [fae](projects/fae) | `fae` | Inference for Fae checkpoints (`.snm`): names the local variables of Luau scripts |
| [libcore](projects/libcore) | `core` | Cross-platform utilities |

## Build

Needs CMake 4.0+, Ninja and Clang. On Windows, run from a Visual Studio developer shell.

```sh
cmake --preset Release
cmake --build --preset Release
ctest --preset Release
```

GPU runtimes are loaded at run time, so no GPU SDK is needed to build. HIP needs ROCm (`CT_ROCM_BIN`, `ROCM_PATH` or
`HIP_PATH` if it is somewhere unusual), CUDA needs the driver and NVRTC (`CT_CUDA_BIN` or `CUDA_PATH`), and Metal ships
with macOS.

## Layout

Each folder under `projects/` is one project: `libfoo` builds static library `foo`, `sofoo` a shared library, and any
other name an executable. See [cmake/languages](cmake/languages/README.md).

## Starting a project

Copy a template into `projects/` and rename the folder; the next configure picks it up.

| Template | Destination |
| --- | --- |
| `templates/native/libtemplate` | `projects/libfoo` (static library) |
| `templates/native/sotemplate` | `projects/sofoo` (shared library) |
| `templates/native/template` | `projects/foo` (executable) |
| `templates/dotnet` | `projects/MyApp` |
| `templates/node` | `projects/my-package` |

## Releases

Push a tag named `<project>-v<version>`, such as `fae-v0.1.0`, to build that project for Linux, Windows and macOS and
publish the archives with their checksums. A new project is releasable once it has `install(... COMPONENT <name>)` and
its name is in the Package step of [build.yml](.github/workflows/build.yml).

## Fae

```sh
fae rename --model fae-2.snm --file script.luau [--device cpu|hip|cuda|metal] [--min-confidence 0.9] [--json]
```

Checkpoints are not part of this repository. To run the checkpoint test, set `FAE_MODEL` to one.

## License

[MIT](LICENSE)
