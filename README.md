![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg)

# int8 MAC

A multiply-accumulate unit that computes the dot product of two signed int8 vectors, time-multiplexing the operands onto a single 8-bit port and reading its 24-bit signed accumulator back over two clock cycles.

[**view in 3D**](https://gds-viewer.tinytapeout.com/?pdk=sky130A&model=https%3A%2F%2Ffwilson12.github.io%2Ftt-sky26c-mac%2F%2Ftinytapeout.oas)

![](gds_render.png)

## How it works

This is a single multiply-accumulate (MAC) unit, a fundamental building block of AI accelerators. Although I could fit only one PE (processing element) onto a 1x1 tile, modern accelerators like Google's TPU construct their matrix multiply units out of grids of up to 256x256 of them, called systolic arrays. Each MAC in the array is a PE holding a stationary weight; activations are skewed and streamed through the array one column at a time, and each PE multiplies its weight by the current activation, adds it to its incoming partial sum (from the PE above), and passes both the activation and its new partial sum to its eastern and southern neighbors, respectively. Each column produces one component of the next layer's pre-activation output, which are routinely sampled as partial sums are fully computed.

Given the area constraint, I adapted my MAC so it could still handle useful machine learning workloads. Instead of receiving an activation from the PE to its left and multiplying it by its active weight, it takes two simultaneously streamed components from weight and activation vectors, multiplies them, and adds the product to a running total in an internal accumulator register. In essence, my MAC performs the job an entire column of PEs would in a systolic array: computing the dot product of two vectors.

The pin constraints drove the rest of the design. Frontier accelerators work mainly with bf16, but at this scale I opted for signed int8 components. Multiplying two 8-bit operands requires 16 bits of input while only 8 are available at a time, so the operands are time-multiplexed by a two-state FSM. Reading the result has the same problem in reverse: a 24-bit accumulator can't be read out on 8 dedicated and 8 bidirectional output pins (`uio_oe = 8'hFF`), so the accumulator is read out over two cycles using the same phase bit.

![](docs/datapath.svg)

## Interface

| Signal        | Dir | Description                                                |
| ------------- | --- | ---------------------------------------------------------- |
| `ui_in[7:0]`  | In  | Operand, signed int8                |
| `uo_out[7:0]` | Out | `acc[7:0]` at phase 0, `acc[15:8]` at phase 1              |
| `uio[7:0]`    | Out | `acc[15:8]` at phase 0, `acc[23:16]` at phase 1            |
| `clk`         | In  | One component per edge, so one pair per two edges          |
| `rst_n`       | In  | Active low synchronous reset. Clears accumulator, operand buffer reg, and phase |

*All 8 bidirectional pins are configured as outputs, so `uio_in` is unused

## How to test

To start a new dot product, hold `rst_n` low for at least one clock edge. This clears the accumulator and forces the FSM to phase 0.

Interleave the two vectors and present one component per rising edge: `x0, y0, x1, y1, ...`

| FSM Phase | `ui_in`                      | What happens                       | `{uio_out, uo_out}` |
| --------- | ---------------------------- | ---------------------------------- | ------------------- |
| 0         | component of vector 1 (`xn`) | captured into the operand register | `acc[15:0]`         |
| 1         | component of vector 2 (`yn`) | `acc <= acc + xn * yn`             | `acc[23:8]`         |

Sample `{uio_out, uo_out}` in phase 0 for the low two bytes, then in phase 1 for the high two; both are driven by the same accumulator value, since the accumulator only updates on the phase 1 edge. The two windows overlap by one byte, since `acc[15:8]` is driven to `uio_out` in phase 0 and on `uo_out` in phase 1. This is a consequence of reading three bytes as two 16-bit slices, which also doubles as extra validation: the testbench asserts the two copies agree, so a phase state desync surfaces instead of corrupting the result.

Note that while a component pair is being fed in, the value being driven out is the accumulator state as of the _previous_ pair.

### Reading the result

After the final pair, the low two bytes are available immediately, but an additional clock edge is needed to return the FSM to phase 1 so the high two bytes can be sampled. That drain edge is a phase 0 edge, so it overwrites the operand register but leaves the accumulator untouched.

Reassemble the two 16-bit windows into the 24-bit accumulator:

```
acc[23:0] = ((hi16 >> 8) << 16) | lo16
```

### Example

![](docs/waveform.png)

`x = [100, -50]`, `y = [-30, 40]`, so the dot product is `100 * -30 + -50 * 40 = -5000`.

Each row is one phase interval: `ui_in` is the value presented during it, the outputs are what the design drives during it, and the behavior column is what the edge closing the interval does.

| FSM Phase | `ui_in`           | Behavior on closing edge    | `uio_out` | `uo_out` | `acc` value        |
| --------- | ----------------- | --------------------------- | --------- | -------- | ------------------ |
| 0a        | x0 = `0x64` (100) | `a <= 100`                  | `0x00`    | `0x00`   | `0x000000` (0)     |
| 1a        | y0 = `0xE2` (-30) | `acc <= acc + 100 * -30`    | `0x00`    | `0x00`   | `0x000000` (0)     |
| 0b        | x1 = `0xCE` (-50) | `a <= -50`                  | `0xF4`    | `0x48`   | `0xFFF448` (-3000) |
| 1b        | y1 = `0x28` (40)  | `acc <= acc + -50 * 40`     | `0xFF`    | `0xF4`   | `0xFFF448` (-3000) |
| 0c        | don't care        | drain edge, `acc` untouched | `0xEC`    | `0x78`   | `0xFFEC78` (-5000) |
| 1c        | don't care        | readout complete            | `0xFF`    | `0xEC`   | `0xFFEC78` (-5000) |

`hi16 = 0xFFEC`, `lo16 = 0xEC78` recombines to `0xFFEC78` => `-5000`

### Range

The accumulator is 24-bit signed, so it holds `-8388608` to `8388607`. The largest magnitude int8 product is `-128 * -128 = 16384`, so up to 511 component pairs are guaranteed not to overflow.

## Running the testbench

The [cocotb testbench](test/test.py) feeds constrained-random vector pairs through the design and checks the readout against a Python golden model.

```
cd test
make   # RTL simulation with Icarus
make GATES=yes  # gate-level simulation against the hardened netlist
```

## More

- [Datasheet source](docs/info.md)
- [Generated datasheet](datasheet.pdf)

## Tiny Tapeout

- [Tiny Tapeout](https://tinytapeout.com)
- [FAQ](https://tinytapeout.com/faq/)
- [Digital design lessons](https://tinytapeout.com/digital_design/)
- [Submit a design](https://app.tinytapeout.com/)
