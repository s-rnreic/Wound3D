# Third-Party Software and Optional Backends

This repository orchestrates external tools and optional repositories. They remain subject to their own licenses, model
terms, installation requirements, and hardware requirements.

## External executables

- COLMAP
- GLOMAP
- FFmpeg

These executables are not installed by `pip` and must be available on `PATH` before a reconstruction run.

## Git submodules

Initialize optional source dependencies with:

```powershell
git submodule update --init --recursive
```

| Submodule | Purpose | Runtime policy |
| --- | --- | --- |
| `external/Deepskin` | Optional DeepSkin masking | Install it in the active environment before selecting `masking.backend: deepskin`. |
| `external/WoundAmbit` | Optional wound-only segmentation backend | Install/configure it in its dedicated environment before selecting `masking.backend: woundambit`. DeepSkin is also required in this mode because it produces the combined wound+tissue mask used to remove background. |

No external repository is cloned, modified, or installed during a pipeline run. Pinning is handled through Git submodule
commits in the parent repository. Review every upstream repository's license and model/data terms before redistribution.

## Third-party license notices

### COLMAP and GLOMAP

COLMAP and GLOMAP are distributed under the following BSD-style license notice:

```text
Copyright (c) 2016, ETH Zurich and UNC Chapel Hill.
Copyright (c) 2016-2026, The COLMAP Contributors.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.

    * Neither the name of ETH Zurich and UNC Chapel Hill nor the names of
      its contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

### WoundAmbit

WoundAmbit is distributed under the **MIT License**. The copyright and full
license text provided by the WoundAmbit project are retained in the
`external/WoundAmbit` submodule.

### DeepSkin

DeepSkin is distributed under the **MIT License**. The copyright and full
license text provided by the DeepSkin project are retained in the
`external/Deepskin` submodule.