# Lightweight Lattice Specimens: Design, FEA and Tensile Testing

**Introduction to Innovative Aerospace Design, Seoul National University, Fall 2024**

Aircraft structures earn their keep by carrying load with as little mass as possible. This project asked a small version of that question: if half the material in the middle of a tensile specimen has to go, which hole pattern keeps the most strength?

I designed lattice specimens in SolidWorks, simulated them, 3D-printed them and pulled them to failure on a universal testing machine over three rounds. My triangular design (2B) carried **1,652 N**, about **three times** the load of the hexagonal and rectangular designs, at 14.84 g. It had the highest strength per gram and absorbed the most energy of the five specimens.

![Tensile results by specimen](images/results_summary.png)

## What I did

- Designed and modeled the round-2 specimens in SolidWorks: the hexagonal (2A) and triangular (2B) lattices, including the reinforced center of 2B.
- Set up the strain and stress simulations: SolidWorks Simulation for 2A and COMSOL Multiphysics for the lattice studies.
- 3D-printed and tensile-tested the specimens with the team, then interpreted the results against the simulations.
- Modeled my own parts for the course's SolidWorks modelling midterm (files in this repo).

The project was a six-person team effort. The team list and credits are at the end.

## Design problem

Each specimen is a flat bar 25 mm wide, 5 mm thick and about 144 mm long, with a lattice region of roughly 55 to 60 mm in the middle. Two rules applied:

1. **Volume.** The lattice region must keep no more than half of its solid volume:

```math
\frac{V_\text{printed}}{V_\text{solid}} \le 0.5
```

   Because every part is a straight extrusion, this is the same as holes covering at least half of the lattice region in plan view. Measured from the CAD top views, the holes cover roughly 45 to 55% of that region.

2. **Constant section.** The section along the thickness (z) axis must not change, so the part is sketched in x-y and extruded. This keeps it printable without supports.

Parts were printed on a Sindoh 3DWOX. The first prints broke early from internal voids, so every specimen after that was printed at 100% infill.

![The four lattice patterns, top view of the SolidWorks models](images/designs_four_patterns.png)

| Round | Specimen | Pattern | Design idea |
|---|---|---|---|
| 1 | 1A | Four rectangular windows | The simplest way to remove half the material. A baseline |
| 1 | 1B | 5 x 11 array of circular holes | Round holes have no corners, so lower stress concentration |
| 2 | 2A | Hexagonal array | Honeycomb-style cells spread load evenly through the struts |
| 2 | 2B | Triangular truss with a reinforced center | Triangles are rigid, keep diagonal load paths and interrupt crack growth. The center is where the earlier specimens tended to fail |
| 3 | 3 | Repeat of 1B | Repeatability check |

## How the data was reduced

The machine records load $F$ and crosshead displacement $\delta$. For every test:

**Engineering stress and strain**, on the gross section $w \times t = 25 \times 5 = 125\ \text{mm}^2$ and length $L_0 = 144\ \text{mm}$, with the preload $F_0$ removed:

```math
\sigma = \frac{F - F_0}{w\,t}, \qquad \varepsilon = \frac{\delta}{L_0}
```

**Elastic slope.** A 200-point window slides along the first half of the curve, and the window with the best straight-line fit sets the slope $E$:

```math
R^2 = 1 - \frac{\sum_i (\sigma_i - \hat\sigma_i)^2}{\sum_i (\sigma_i - \bar\sigma)^2}
```

**Yield**, by the 0.1% offset method: the point where the curve meets the line $\sigma = E(\varepsilon - 0.001)$.

**Ultimate tensile stress**, $\sigma_\text{UTS} = \max \sigma$.

**Fracture energy** per unit volume, the area under the curve by the trapezoid rule:

```math
U = \int_0^{\varepsilon_f} \sigma\, d\varepsilon \approx \sum_i \tfrac{1}{2}(\sigma_i + \sigma_{i-1})(\varepsilon_i - \varepsilon_{i-1})
```

The record is cut at the last point above 80% of peak stress, so $\varepsilon_f$ is the strain where the load has fallen to 80% of its peak.

**Normalizing by mass** $m$ makes designs of different weight comparable: $\sigma_\text{UTS}/m$ and $U/m$.

The script is `tensile_analysis.py`.

## Results

| Specimen | Mass (g) | Peak load (N) | Yield (MPa) | UTS (MPa) | Strain at 80% drop | Fracture energy (kJ/m³) | UTS per gram (kPa/g) | Energy per gram ((kJ/m³)/g) |
|---|---|---|---|---|---|---|---|---|
| 1A rectangular | 15.74 | 565 | 4.01 | 4.52 | 0.0104 | 33.1 | 287 | 2.1 |
| 1B circular | 15.85 | 1,171 | 7.08 | 9.37 | 0.0116 | 57.0 | 591 | 3.6 |
| 2A hexagonal | 13.91 | 558 | 4.17 | 4.46 | 0.0202 | 71.0 | 321 | 5.1 |
| **2B triangular** | **14.84** | **1,652** | 3.85 | **13.22** | 0.0195 | **156.9** | **891** | **10.6** |
| 3 (repeat of 1B) | 16.55 | 614 | 4.89 | 4.91 | 0.0097 | 33.5 | 297 | 2.0 |

![Stress-strain curves of all five specimens](images/stress_strain_all_designs.png)

2B leads on peak load, UTS, UTS per gram, fracture energy and energy per gram. 1B has the highest offset yield and yield per gram (447 kPa/g). For 2B, though, the offset yield should not be read as a material yield (see the analysis below).

![Specimens 2A and 2B compared](images/stress_strain_2A_vs_2B.png)

## Analysis

### 1. Shape mattered more than how much material was left

The narrowest cross-section sets the net area that carries the load. Define the net-section fraction $\varphi = w_\text{net,min}/w$ and the net-section stress at failure:

```math
\sigma_\text{net} = \frac{\sigma_\text{UTS}}{\varphi}
```

From the CAD top views:

| Specimen | Narrowest net width, $\varphi$ | $\sigma_\text{net}$ at failure |
|---|---|---|
| 1A | about 0.44 | about 10 MPa |
| 2B | about 0.43 | about 31 MPa |

1A and 2B left almost the same width of material at their weakest section, yet 2B carried 2.9 times the load. The difference is geometry. 1A cracked straight across at the cross-bar where four sharp window corners meet (photo below), which is classic corner stress concentration. In the 1A simulation, rounding those corners with 1 mm fillets cut peak stress by 29%:

```math
1 - \frac{1.614\ \text{MPa}}{2.279\ \text{MPa}} = 0.29
```

2B's triangular truss splits the load across many diagonal struts. When one corner starts to yield, its neighbors pick up the load instead of the section unzipping. That fits the shape of its curve: 2B kept climbing to 13.2 MPa and then dropped slowly, which is why its fracture energy is 2.2 times that of the next-best design.

The struts of 1B and 2A are only one or two pixels wide in the CAD images, too thin to measure $\varphi$ reliably, so they are left out of this table.

### 2. Simulation and test agree on where the real strength lies

![Von Mises stress in the hexagonal specimen 2A, SolidWorks Simulation](images/sim_2A_solidworks_von_mises.png)

Under a 1,000 N pull, the SolidWorks model of 2A peaks at 48.2 MPa von Mises on the struts between hexagons. The gross nominal stress is $1000/125 = 8$ MPa, so the effective stress concentration on the gross section is

```math
K_\text{eff} = \frac{\sigma_\text{max}}{\sigma_\text{nom}} = \frac{48.2}{8.0} \approx 6
```

The simulation predicted 2A would still be elastic at 1,000 N, but the printed part broke at 558 N. If the model is linear, the peak strut stress at the real failure load is

```math
48.2 \times \frac{558}{1000} \approx 27\ \text{MPa}
```

That is close to the 31 MPa net-section stress at which 2B failed. Two independent routes give a strut strength of roughly 27 to 31 MPa for the printed plastic, about half of the 60 MPa yield in the material card used in simulation. FDM layer bonding and residual voids are the likely reasons. The lesson for the next design: calibrate the material card with a plain printed bar before trusting a strength prediction.

![Specimen 1A under a 100 N pull, with and without 1 mm fillets](images/sim_1A_fillet_comparison.png)

### 3. What the curves can and cannot say

- **Stiffness.** The elastic slope of the curves is under 1 GPa (about 0.8 GPa for 2A), far below the 3.5 GPa of the material. Strain here comes from crosshead travel over the whole specimen, so it includes grip seating (the small toe at the start of each curve) and machine compliance. I therefore do not report a modulus, and I treat strain values as relative between specimens, not absolute.
- **Yield.** On 1B and 2B the curve has a kink near 0.004 strain and then keeps rising. The offset method locks on to that kink, which is why 2B shows a "yield" of 3.85 MPa and then carries 13.2 MPa. UTS and fracture energy are the more trustworthy measures for ranking these designs.
- **Repeatability.** Specimen 3 used the same CAD file as 1B but weighed 4.4% more (16.55 g against 15.85 g) and reached 48% less strength. Something changed between sessions. The print came out heavier, and the raw export for that test used a different displacement unit (the script scales it differently), which points to a changed machine setup. With one specimen per design, 2B's lead is a strong single result, not a statistically confirmed ranking.

## Photos

| | |
|---|---|
| ![Specimen 1A after the test](images/specimen_1A_after_test.jpg) | 1A after testing. The crack runs across the cross-bar where the four window corners meet. |
| ![Circular-pattern specimen after the tensile test](images/specimen_circular_after_test.jpg) | Circular-pattern specimen after testing. It failed at the end of the hole array, where the lattice meets the solid grip section. |
| ![Specimen 3 on the lab balance](images/specimen_3_mass_16.55g.jpg) | Specimen 3 on the lab balance at 16.55 g, the mass used to normalize its results. |
| ![Specimens printed on one plate](images/round1_print_on_plate.jpg) | Circular and rectangular patterns printed on one plate. |

## What I would do next

1. Print three to five specimens of each design, so I can test differences for significance.
2. Fit the material card to a plain printed tensile bar, then re-run the simulations.
3. Measure strain on the specimen itself with an extensometer to get a real modulus.
4. Have a fixed base geometry and vary a single parameter at a time (hole shape, size, spacing, orientation), as my team's final report proposes.
5. Add fillets at every strut junction of 2B to see how far the triangular truss can go.

## Repository contents

| File | What it is |
|---|---|
| `Group3_Project report final.pdf` | Full team report |
| `tensile_analysis.py` | Tensile data reduction and plotting (written by teammate Rafael Lodewyckx) |
| `images/` | Design views, simulation results, stress-strain curves, results chart and test photos |
| `prob1.SLDPRT`, `prob-2.SLDPRT`, `prob-3.SLDPRT` | My SolidWorks parts from the course's modelling midterm |

## Team

Rafael Lodewyckx, Vanessa Chu, Weihao Chao, Ian Musembi, Kylian Dubois, Isaac Quiroz Morales
