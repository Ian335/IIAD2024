# Lattice Specimens for Tensile Testing

**Introduction to Innovative Aerospace Design, Seoul National University, Fall 2024 (team of six)**

We designed, 3D-printed and tensile-tested lattice specimens to find which hole pattern carries the most load for its weight. Four patterns went through three rounds of design, printing and testing. The triangular-hexagonal pattern (specimen 2B) reached 13.2 MPa ultimate stress at 14.84 g, the highest normalized strength and fracture energy of the group. The report also documents what did not hold up: the retest of the circular design came out roughly half as strong as its first run.

![Tensile results by specimen](images/results_summary.png)

## The brief

- Remove 50% of the volume in the design area compared with a solid part.
- Keep the cross-section identical along the extrusion (z) axis so the part can be printed simply.
- Design in CAD, print on a Sindoh 3DWOX printer at 100% infill, then pull to failure and compare.

## What we tested

![The four lattice patterns, top view of the CAD models](images/designs_four_patterns.png)

| Round | Specimen | Pattern | Why we tried it |
|---|---|---|---|
| 1 | 1A | Four large rectangular holes | Simple, light baseline; fillets (1 mm) lowered peak x-stress in a 100 N simulation |
| 1 | 1B | Circular hole array | Round holes avoid corner stress concentrations |
| 2 | 2A | Hexagonal array | Even stress spread; the only design simulated in SolidWorks (max von Mises 48.2 MPa against a 60 MPa yield, at 1,000 N) |
| 2 | 2B | Triangular pattern (called triangular-hexagonal in our slides) with a reinforced centre, where fracture usually starts | Triangles resist deformation and interrupt crack growth |
| 3 | Specimen 3 | Repeat of 1B | A repeat test of the circular design |

Our first prints broke unexpectedly because of internal voids, so we moved to 100% infill.

The other specimens were simulated in COMSOL Multiphysics. The mesh for 2B failed repeatedly, so its performance rests on the physical test alone.

### Simulation

![Specimen 1A under a 100 N pull, with and without 1 mm fillets](images/sim_1A_fillet_comparison.png)

Adding 1 mm fillets to the rectangular windows of 1A cut the peak x-stress from 2.279 MPa to 1.614 MPa, about 29% lower, by spreading load away from the corners.

![Von Mises stress in the hexagonal specimen 2A, SolidWorks Simulation](images/sim_2A_solidworks_von_mises.png)

Specimen 2A, fixed at one end and pulled with 1,000 N at the other. The peak von Mises stress of 48.2 MPa sits on the thin struts between hexagons, below the 60 MPa yield strength set for the material.

## Results

| Specimen | Mass (g) | Yield (MPa) | UTS (MPa) | Strain at failure | Fracture energy (kJ/m³) | UTS per gram (kPa/g) | Fracture energy per gram ((kJ/m³)/g) |
|---|---|---|---|---|---|---|---|
| 1A rectangular | 15.74 | 4.01 | 4.52 | 0.0104 | 33.1 | 287 | 2.1 |
| 1B circular | 15.85 | 7.08 | 9.37 | 0.0116 | 57.0 | 591 | 3.6 |
| 2A hexagonal | 13.91 | 4.17 | 4.46 | 0.0202 | 71.0 | 321 | 5.1 |
| **2B triangular-hex** | **14.84** | 3.85 | **13.22** | 0.0195 | **156.9** | **891** | **10.6** |
| 3 (repeat of 1B) | 16.55 | 4.89 | 4.91 | 0.0097 | 33.5 | 297 | 2.0 |

Yield strength uses the 0.1% offset method on the most linear 200-point window of each curve. Specimen 2B has the highest normalized strength and energy absorption. Specimen 1B has the highest yield strength per gram (447 kPa/g).

![Stress-strain curves of all five specimens](images/stress_strain_all_designs.png)

![Specimens 2A and 2B compared](images/stress_strain_2A_vs_2B.png)

The two round-2 designs had almost the same mass, yet 2B carried about three times the stress of 2A before failing.

![Specimen 1A after the test](images/specimen_1A_after_test.jpg)

## Photos

| | |
|---|---|
| ![Circular-pattern specimen after the tensile test](images/specimen_circular_after_test.jpg) | A circular-pattern specimen after the tensile test. It fractured through the hole array, at its edge. |
| ![Specimen 3 on the lab balance](images/specimen_3_mass_16.55g.jpg) | Specimen 3 on the lab balance at 16.55 g, the mass used to normalize its results. |
| ![Specimens printed on one plate](images/round1_print_on_plate.jpg) | Circular and rectangular patterns printed together on one plate. |

## Limits of these results

- **One specimen per design.** The repeat of 1B (specimen 3) used the same pattern but weighed 0.7 g more and reached 4.91 MPa against 9.37 MPa the first time. The team suspected tensile machine calibration. Until each design is tested several times, 2B's lead is a promising single result, not a confirmed ranking.
- **Simulation and test did not line up** for the patterns we could simulate, and 2B could not be simulated at all.
- **Material properties in simulation.** Every simulation used one custom plastic: Young's modulus 3.5 GPa, Poisson's ratio 0.35, density 1,250 kg/m³, tensile strength 50 MPa, yield strength 60 MPa. The report calls it PVC. The filament that was actually printed is not recorded.
- **Inconsistent parameters across specimens** made it hard to isolate one variable. The report's "further studies" section proposes a fixed base geometry with one hole parameter varied at a time (shape, size, spacing, orientation).

## Analysis code

`tensile_analysis.py` was written by teammate Rafael Lodewyckx and is shared here with the team's work. It turns the raw load and displacement export from the tensile machine into stress-strain curves. It converts load to stress (25 mm x 5 mm section) and displacement to strain (144 mm gauge length), zeroes the initial load, finds the most linear region by sliding-window R², estimates yield with a 0.1% offset, and integrates the curve for fracture energy.

## Repository contents

| File | What it is |
|---|---|
| `Group3_Project report final.pdf` | Full team report |
| `tensile_analysis.py` | Tensile data processing and plotting |
| `images/` | Design views, simulation results, stress-strain curves, results chart and test photos |
| `prob1.SLDPRT`, `prob-2.SLDPRT`, `prob-3.SLDPRT` | My SolidWorks parts from the modelling midterm exam in this course (three problems) |

## My part

I modeled the hexagonal (2A) and triangular (2B) specimens in CAD and ran the strain simulations in COMSOL Multiphysics.

## Team

Rafael Lodewyckx, Vanessa Chu, Weihao Chao, Ian Musembi, Kylian Dubois, Isaac Quiroz Morales
