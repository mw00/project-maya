<!-- SPDX-License-Identifier: Apache-2.0 -->
# GGUF quantised weights for Maya-Core

## Scope

The weight reader converts 25 block formats and four scalar formats to binary32. The layout table below gives a Maya record name for each of the 25. The scalars are F32, F16, BF16 and F8_E4M3. The file reader also knows the sizes of Q8_1, Q8_K, I8, I16, I32, I64 and F64, but the weight decoder rejects those seven.

Two size-only records, SummedBytes and GroupBytes, describe Q8_1 and Q8_K. All records are checked for size, alignment and field offsets. The IQ codebooks are in one data file. Parity masks and device packing follow from those values.

### Counts and data the header provides

| Count | Value | Formats |
| --- | ---: | --- |
| binaryCount | 128 | Q1_0 |
| pairCount | 64 | Q2_0 |
| centredFourCount | 32 | Q4_0 |
| affineFourCount | 32 | Q4_1 |
| centredFiveCount | 32 | Q5_0 |
| affineFiveCount | 32 | Q5_1 |
| signedByteCount | 32 | Q8_0 |
| curveCount | 32 | IQ4_NL |
| mxCount | 32 | MXFP4 |
| nvCount | 64 | NVFP4 |
| largeCount | 256 | the K, ternary and IQ records except IQ4_NL |

Counts can be shared when equal. NVFP4 groups have 16 values.

| Data | Element and count | Where it comes from |
| --- | --- | --- |
| ternaryRows | 2,048 unsigned 64-bit containers of signed bytes | codebook iq1s |
| ternaryPairs | 2,048 unsigned 32-bit containers of biased nibbles | generated from ternaryRows, rule below |
| twoRows256 | 256 unsigned 64-bit words | codebook iq2xxs |
| twoRows512 | 512 unsigned 64-bit words | codebook iq2xs |
| twoRows1024 | 1,024 unsigned 64-bit words | codebook iq2s |
| threeRows256 | 256 unsigned 32-bit words | codebook iq3xxs |
| threeRows512 | 512 unsigned 32-bit words | codebook iq3s |
| evenMask | 128 unsigned bytes | generated, sign rule below |
| laneMask | 128 unsigned 64-bit words | generated, sign rule below |
| curveLevels | 16 signed bytes | codebook iq4nl |
| twiceE2M1 | 16 signed bytes | generated from the E2M1 description below |
| ternaryShift | exactly 1/8 in binary32, for both IQ1 formats | constant |

Host values must be usable from ordinary C++ and from vector loads. Device values must be visible to CUDA, HIP, SYCL and host emulation, including translation units that need both views.

## File layout

One row in this table describes one repeated unit. Numbers after the field names are byte lengths, in file order. Field boundaries are byte offsets a reader can assert at compile time. The letters D, A and M each represent one binary16 number stored as raw bits. D gives a multiplier, A an additive intercept and M a multiplier for a subtracted minimum. Other fields consist of bytes except where a wider view is stated. Word order is little-endian throughout. No padding appears between blocks.

| ID | GGUF | Maya record | Values | Bytes | Fields in order |
| ---: | --- | --- | ---: | ---: | --- |
| 2 | Q4_0 | CentredFour | 32 | 18 | D 2, codes 16 |
| 3 | Q4_1 | AffineFour | 32 | 20 | D 2, A 2, codes 16 |
| 6 | Q5_0 | CentredFive | 32 | 22 | D 2, fifth bits 4, codes 16 |
| 7 | Q5_1 | AffineFive | 32 | 24 | D 2, A 2, fifth bits 4, codes 16 |
| 8 | Q8_0 | SignedBytes | 32 | 34 | D 2, signed codes 32 |
| 10 | Q2_K | GroupTwo | 256 | 84 | factors 16, codes 64, D 2, M 2 |
| 11 | Q3_K | GroupThree | 256 | 110 | nonnegative bits 32, codes 64, factors 12, D 2 |
| 12 | Q4_K | GroupFour | 256 | 144 | D 2, M 2, factors 12, codes 128 |
| 13 | Q5_K | GroupFive | 256 | 176 | D 2, M 2, factors 12, fifth bits 32, codes 128 |
| 14 | Q6_K | GroupSix | 256 | 210 | low nibbles 128, upper pairs 64, signed factors 16, D 2 |
| 16 | IQ2_XXS | LatticeTwo256 | 256 | 66 | D 2, mixed records 64 |
| 17 | IQ2_XS | LatticeTwo512 | 256 | 74 | D 2, index and sign words 64, factors 8 |
| 18 | IQ3_XXS | LatticeThree256 | 256 | 98 | D 2, combined indices and controls 96 |
| 19 | IQ1_S | ShiftedOctets | 256 | 50 | D 2, index lows 32, controls 16 |
| 20 | IQ4_NL | CurveFour | 32 | 18 | D 2, codes 16 |
| 21 | IQ3_S | LatticeThree512 | 256 | 110 | D 2, index lows 64, index highs 8, signs 32, factors 4 |
| 22 | IQ2_S | LatticeTwo1024 | 256 | 82 | D 2, combined lows and signs 64, index highs 8, factors 8 |
| 23 | IQ4_XS | GroupCurveFour | 256 | 136 | D 2, high factor pairs 2, low factor nibbles 4, codes 128 |
| 29 | IQ1_M | SplitShiftOctets | 256 | 56 | index lows 32, upper controls 16, scale fragments 8 |
| 34 | TQ1_0 | TritFraction | 256 | 54 | main fractions 48, tail fractions 4, D 2 |
| 35 | TQ2_0 | TritPairs | 256 | 66 | codes 64, D 2 |
| 39 | MXFP4 | MicroscaleFour | 32 | 17 | exponent 1, codes 16 |
| 40 | NVFP4 | QuarterScaleFour | 64 | 36 | scale bytes 4, codes 32 |
| 41 | Q1_0 | BinarySigns | 128 | 18 | D 2, bits 16 |
| 42 | Q2_0 | AdjacentPairs | 64 | 18 | D 2, codes 16 |

Two further records are known by size only: ID 9, Q8_1, with 32 values in 36 bytes (D 2, scaled sum 2 as binary16, signed codes 32), and ID 15, Q8_K, with 256 values in 292 bytes (binary32 factor 4, signed codes 256, sixteen signed 16-bit partial sums 32). Both describe signed bytes times the factor. The sums are auxiliary. No supported row conversion exists for either in this engine. IDs 24 through 28 are single I8, I16, I32, I64 and F64 elements occupying 1, 2, 4, 8 and 8 bytes. Internal FITQ and load-time integer views are outside the GGUF type space.

## Arithmetic conventions

Index from zero, with bit 0 least significant. Signed bytes use two's complement. Where a number is described as biased, subtract the bias as an integer before converting to float. A field split into adjacent pairs, nibbles or bits is read from least significant to most significant within each byte unless a different order is specified. A split nibble group of 2L values consumes L bytes. Byte j holds the code for output j below the code for output j+L. Iterate groups in storage order.

Widen the half fields before arithmetic. Use binary32 round-to-nearest, ties-to-even, after each floating operation. Preserve subnormals and signed zeros. Evaluate the scale products first, then the code product, then the intercept or minimum, with no fused arithmetic. A zero field does not justify skipping the arithmetic. For example, Q1_0 with all bytes zero produces negative zeros. Arithmetic on invalid products such as infinity times zero may yield a platform-specific NaN. The reference vectors record the bits observed on x86-64.

Rows consist of whole blocks of one type. Zero length works for supported types. Reject a negative length, a partial block or an unknown type. A mismatch between the format size and container size disables conversion. File addresses can be unaligned even if a record type has natural alignment.

### Scalar records

* ID 0, F32, one value in four bytes. Preserve all binary32 bits including NaN payloads.
* ID 1, F16, one in two bytes. IEEE binary16 has a sign, five exponent bits with bias 15 and ten fraction bits. Exponent zero gives signed fraction integer times 2⁻²⁴. Preserve infinity and widen NaN payloads to the high fraction bits, setting the quiet bit.
* ID 30, BF16, one in two bytes. Its bits form the upper half of the binary32 word, with the lower half zero, including for NaNs.
* ID 43, F8_E4M3, one per byte. Bit 7 is the sign. For the low seven bits, let e be the upper four and m the remaining three. Define U as m × 2⁻⁹ for e zero and (8+m) × 2^(e−10) otherwise. Apply the sign, including to zero. The two bytes 127 and 255 both give positive quiet NaN with word 0x7fc00000. The maximum finite magnitude is 448.

### Small integer blocks

* Q1_0 reads successive bits. A set bit gives D, a clear bit gives −D.
* Q2_0 reads four adjacent two-bit codes per byte. Code q gives (q−1) × D. Code 3 is valid on read and gives 2D.
* Q4_0 and Q4_1 take one split nibble group of 32. With unsigned code q the results are (q−8) × D and q × D + A respectively.
* Q5_0 and Q5_1 extend that split group using the bit at the output position in a single 32-bit field. A set bit adds 16 to the nibble. The resulting unsigned q gives (q−16) × D or q × D + A respectively.
* Q8_0 multiplies each signed byte by D, including the code −128.

### Groups with integer factors

In a two-bit plane of 128 values, 32 bytes supply four rows of 32 outputs. At column j, read the pair at bit position 2r in byte j for row r. Start a fresh plane for the second half. All factor indices below use the absolute output position in the block.

* **Q2_K.** Use two such planes. Every 16 outputs have one factor byte, with gain s in the low nibble and minimum coefficient t in the high nibble. Unsigned pair q gives (D × s) × q − M × t.
* **Q3_K.** Read the pair q as above. The separate 32-byte map uses the same column j and the absolute row number 0 through 7 as the bit position. A set bit retains q. A clear bit changes it to q−4. The 16 factors cover 16 outputs each. For factor g, its low four bits come from byte g modulo 8 of the factor area, low nibble for g below 8 and high nibble otherwise. Its two high bits come from byte 8 + (g modulo 4), pair number floor(g/4). Subtract 32 from the reconstructed six-bit factor. Multiply D by this signed factor, then by the signed code.
* **Q4_K and Q5_K.** Four split nibble groups of 64 give the low code bits. In Q5_K, bit r of fifth-bit byte j adds 16 for column j of absolute 32-value row r. Each row has its own gain s and minimum coefficient t. For rows 0 through 3, the bottom six bits of factor bytes r and r+4 respectively give s and t. For row r+4, the two nibbles in factor byte 8+r give the low four bits of its gain and minimum coefficient respectively. Complete each using the top two bits of the corresponding earlier byte r or r+4. Apply (D × s) × q − M × t. Both six-bit fields are unsigned.
* **Q6_K.** In each half of 128 outputs, read one split nibble group of 128 and a two-bit plane of 128. The pair supplies bits 4 and 5 of the code. Subtract 32 from the resulting six-bit integer. Each consecutive 16 outputs use one signed factor byte s. The result is (D × s) × signed code.

### Ternary records

**TQ2_0** uses two of the 128-value planes above. Its result is (q−1) × D. The fourth code still produces 2D even though a normal writer uses three levels.

**TQ1_0** interprets a byte b as the fraction b/256. Digit r, starting at zero, is floor(3 × fractional_part(3^r × b/256)). Subtract one from the digit and multiply by D. This specifies every possible byte, including noncanonical encodings. The first 32 bytes each give five digits, then 16 bytes each give five, then four bytes each give four. Within each of these three regions, take digit zero of every byte in order before digit one of every byte, and so on. The boundaries in output values are 160, 240 and 256.

### FP4 records and reproducible levels

The [Microscaling data formats paper, table 1](https://arxiv.org/pdf/2310.10537) identifies the 32-element MXFP4 grouping and E2M1 format. The [public E2M1 description](https://onnx.ai/onnx/technical/float4.html#e2m1) gives a sign bit, two exponent bits with bias one and one fraction bit. For sign zero, codes 0 through 7 in order give 0, ½, 1, 1½, 2, 3, 4, 6. Codes 8 through 15 negate those levels. The engine represents twice each level as a signed integer, so the two zeros coincide. In order the doubled levels are **0, 1, 2, 3, 4, 6, 8, 12, 0, −1, −2, −3, −4, −6, −8, −12**. The following multipliers already include division by two.

* **MXFP4.** One split nibble group of 32. For scale byte c, multiply the doubled level by 2^(c−128). Codes 0 and 1 give binary32 subnormal multipliers. Code 255 is used numerically by this reader and can lead to overflow. Avoid forming an unhalved scale first.
* **NVFP4.** Four consecutive split nibble groups of 16 each consume eight payload bytes. Use scale byte c at the same group number. For c exactly 127 use positive zero. Otherwise use half of U from the E4M3 section with the top bit discarded. In particular, byte 255 gives multiplier 240. The exception is tested before discarding the top bit.

## IQ data, parity and sign rules

Take a grid row in the order stored in `maya-core/src/quant/iq_grids.inc`. The first lane is the least significant byte of the corresponding host word. A four-lane grid uses one 32-bit word and an eight-lane grid uses one 64-bit word. IQ2 and IQ3 lanes are unsigned magnitudes. IQ1 and the IQ4 curve have signed values. The data file holds the IQ1 rows followed by the five magnitude tables in the order listed above and then the IQ4 curve.

**Packed IQ1 for devices.** Add one to each of the eight signed lanes, mapping −1, 0, 1 to 0, 1, 2. Byte j of the device word carries biased lane j in the low nibble and biased lane j+4 in the high nibble, for j from 0 to 3. This packing is independent of the IQ1 shifts.

**Signs.** For seven-bit input p, retain its seven bits and set bit 7 exactly when p has an odd count of set bits. Thus the compact mask always has even parity. For example p=1 gives 129 and p=3 gives 3. Each set bit negates the corresponding magnitude. The expanded 64-bit mask has byte j equal to 255 for a set bit j and zero otherwise. The one-hot mask for lane j is 2^j. Direct eight-bit sign fields have no parity restriction.

**Shared control word.** In IQ2_XXS and IQ3_XXS one unsigned 32-bit word serves each row of 32 outputs. Its low 28 bits are four consecutive seven-bit sign inputs, starting at bit positions 0, 7, 14 and 21. Each governs one octet. The upper nibble supplies factor s.

### Two-bit and three-bit lattice families

For each result multiply the row or subgroup multiplier by the grid magnitude, then apply the lane sign. For a pair of four-lane grid rows the first supplies the earlier four lanes and the second the later four.

* **IQ2_XXS.** Eight consecutive eight-byte records follow D. Each has four one-byte indices into iq2xxs followed by the shared control word. Each index gives eight values. The 32-value multiplier is D × (s+½) × ¼.
* **IQ2_XS.** Read 32 little-endian 16-bit words. The lower nine bits index iq2xs, and the remaining seven supply the parity input. The final eight bytes hold 16 factor nibbles in order, one per 16 outputs. Use D × (s+½) × ¼.
* **IQ2_S.** The combined field begins with 32 index bytes and ends with 32 direct sign masks. For each octet, extend its index with the corresponding two-bit field in the eight high-index bytes, four fields per byte. Lookup uses iq2s. Factor nibbles and multiplier are as for IQ2_XS.
* **IQ3_XXS.** Split the combined field into 64 one-byte indices into iq3xxs followed by eight shared control words. Each pair of indices supplies an octet. Use D × (s+½) × ½ per 32 outputs.
* **IQ3_S.** Each of 64 index bytes is extended by one bit at the same ordinal in the eight-byte high part. Use iq3s. Each pair of indices has one direct sign mask. The last four bytes supply eight factor nibbles, one per 32 outputs. Use D × (2s+1).

### Shifted and nonlinear families

* **IQ1_S.** One index byte per octet, one 16-bit control per 32 values. The first twelve bits of a control give four successive three-bit upper parts for that row's indices. Bits 12 through 14 give s and bit 15 selects the shift. For each signed iq1s lane v the result is (D × (2s+1)) × (v + shift). A clear shift bit means +⅛ and a set bit means −⅛.
* **IQ1_M.** The first 32 bytes are the low parts of the same grid indices. For each octet one control nibble supplies three upper index bits and the shift bit above them. The last eight bytes are four little-endian 16-bit words. In increasing word order their top nibbles form the binary16 bits of D, least significant nibble first. Each word's remaining twelve bits contain four consecutive three-bit factors s, one per 16 outputs. Use the IQ1_S equation with these finer shift and scale boundaries.
* **IQ4_NL.** One split nibble group of 32 selects signed values from iq4nl. Multiply each by D.
* **IQ4_XS.** Eight split nibble groups of 32 use that same curve. Each group has a six-bit factor. The ordered two-bit fields of the first 16-bit word after D supply its upper bits. The next four bytes give its low nibbles in order. Subtract 32 from the assembled factor. Multiply D by this signed factor, then by the curve value.

## Rounding when writing

These are compatibility notes for the existing writers on ordinary finite data. The vectors test reading only. The K and IQ formats are read-only here. Let H be the largest absolute value in the block or specified subgroup. In the integer and ternary writers below use the binary32 reciprocal of the unrounded scale, taking reciprocal zero for zero scale. Multiply by that reciprocal before rounding. Store half fields by binary16 conversion.

* Scalar narrowing to F16, BF16 and E4M3 rounds to nearest with ties to even. F16 overflow starts at magnitude 65520 and yields signed infinity. NaNs narrow to a signed quiet half with payload field 0x200. BF16 keeps the top payload bits and quiets NaNs. E4M3 saturates magnitudes at 448, including infinities, and maps NaN to byte 127.
* Q1_0 uses the mean absolute value accumulated in order in binary32. Both zeros count as nonnegative. Q2_0 uses H, rounds scaled values to nearest with ties away from zero, adds one and limits codes to 0 through 3. Q8_0 uses H/127 and the same tie rule with no added bias.
* Q4_0 and Q5_0 take the first signed value of maximum magnitude, starting from positive zero, and divide it by −8 or −16 respectively. To the scaled value add 8½ or 16½, truncate towards zero and cap at 15 or 31. This admits a negative scale. Q4_1 and Q5_1 store the minimum for A and use the range divided by 15 or 31 for D. Subtract the unrounded minimum before scaling, add ½ and truncate towards zero. A constant block has zero scale.
* Both ternary writers use H and round scaled inputs with ties away from zero before adding one. For TQ1_0 the five digits form a base-three integer v, earliest digit most significant. Append a zero digit to each four-digit tail. Store the ceiling of 256v/243.
* MXFP4 uses scale byte zero for H zero. Otherwise use the low byte of floor(log₂ H) + 125, with the logarithm evaluated in double and rounded to binary32 before the floor. NVFP4 uses H/6 for each 16-value group. For this positive scale below 2⁻⁶ round in steps of 2⁻⁹, halfway up, capped at seven steps. For normal values keep three fraction bits and increment on a set first discarded bit. A rounded exponent field reaching 15, or a value at least 256, gives byte 126. Zero produces byte zero. In both FP4 formats choose the code minimising absolute error against the actual decoded levels, taking the lowest code on a tie.

## Conformance

The only data that cannot be generated from the rules above are the seven codebooks. A reader conforms when it reproduces the reference vectors word for word, signed zeros included, and when its record sizes and field offsets equal the layout table.
