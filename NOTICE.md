# NOTICE

## HyperLing v0.2.0

Portions of this repository are derived from **HyperLing v0.2.0**
(<https://github.com/neyisyavuz-afk/hyperling>, commit `01c396c`, author
[@neyisyavuz-afk](https://github.com/neyisyavuz-afk)), which is licensed under the
MIT License.

The ported portions include the PF2/PF3 fused MLA prefill kernels and their host
arithmetic / launch plan, the I2 one-pass MLA decode kernel, the MTP KV-row
catch-up idea, and the forced-tool / as-written prompt-prefix fixes, together
with their adapted integration, tests, and server glue. The corresponding
kernel files carry a short notice:

- `src/ling/ling_mla_pf.hpp`
- `src/ling/ling_mla_plan.hpp`
- `src/ling/ling_kernels.cu`
- `src/ling/ling_kernels.cuh`

The copyright and permission notice from the HyperLing LICENSE is reproduced
below.

```
MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 the HyperLing contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
