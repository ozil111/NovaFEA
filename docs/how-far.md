# How far can an open-source finite element solver go?

I think an open-source solver can match a commercial code for a well-defined set of engineering problems. What I’m curious about is how much ground one engineer with experience in solver development can cover now that we have AI to help with the work.

I’m working on [NovaFEA](https://github.com/ozil111/NovaFEA), a structural finite element solver written in C++. If I had to pick one part of the code to show another solver developer, I’d pick enhanced hourglass control for C3D8R.

I reran a large-displacement bending case while writing this. Excluding the fixed end, there are 32 nodes and 96 displacement components. I rounded the NovaFEA results to float32 and compared them with the displacements exported from the Abaqus ODB. **All 96 values matched exactly at that precision.**

## C3D8R with enhanced hourglass control

The [test case is T07](https://github.com/ozil111/NovaFEA/blob/main/test_case/implicit/element/c3d8r/large_deformation/T07_LG/T07_LG.inp). It’s a cantilever of length 8, with eight bricks along its length and just one over the cross section. The intermediate sections are offset alternately in opposite directions along x. Some are also 20% taller. One end is fixed and each of the four nodes at the other end carries a transverse force of 15,000. The material is linear elastic, with NLGEOM on.

![T07 at the final increment. The original mesh is gray. Abaqus nodes in orange overlay the deformed NovaFEA mesh in teal. The bars show the largest absolute U2 difference at each cross section.](t07-enhanced.svg)

The displacement scale is 1:1. Node 36 moves 4.733 units, over half the original length of the cantilever.

One detail I’d want to know about any bending benchmark using C3D8R is which hourglass control was used. In this input deck the solid section refers to EC-1. A few lines further down you’ll find `HOURGLASS = ENHANCED`.

An eight-node brick has 24 displacement degrees of freedom. In the linearized problem the strain-displacement matrix at one integration point has at most six independent rows. Allow for the six rigid body modes and in the usual full-rank case you’re left with 12 hourglass modes. You can get excellent agreement on the average stress in a regular brick under uniform tension while barely exercising the hourglass control. With one element through the depth in bending, the stiffness contributed by the stabilization matters a great deal.

The [large-deformation, linear elastic implementation](https://github.com/ozil111/NovaFEA/blob/main/system/element/c3d8r/C3D8RLargeDeformation.cpp) in NovaFEA uses Puso’s enhanced assumed strain formulation. Near the end of the element routine there’s a line that reads `f_int = f_0 + f_stab`. The first term is the contribution from the mean stress. The second is the stabilization force.

Most of the work I want to discuss is in that second term. Suppose the element already carries a stabilization force at the end of one increment and rotates substantially during the next. How do you carry that history into the new configuration? How much force does the current increment add? For an implicit solver you also need the variation of these terms with nodal displacement. It’s quite possible to get the internal force right and still give Newton’s method a poor tangent.

The code computes the hourglass vectors using the geometry at the start of the increment, updates the stabilization terms recursively and adds their tangent contribution to the element stiffness. T07 exercises this on a distorted mesh with substantial rotation. The tip load is prescribed, so where the free end winds up is a prediction.

Here’s how I got the count of 96. I matched U1, U2 and U3 by node label in the final frame, initially keeping NovaFEA’s double precision output. The largest absolute component difference was in U2 at node 17.

- Abaqus ODB export gave 4.180370807647705
- NovaFEA gave 4.180371025102963

The difference is about 2.17 × 10⁻⁷. Round the second number to float32 and you get the first. The same check passes for every component at every free node. I excluded the four nodes at the fixed end because their displacements are prescribed.

If you look up T07 in the [published comparison](https://github.com/ozil111/NovaFEA/blob/main/docs/validation/20261204T074650654873Z.md), you’ll see a maximum absolute difference of 2.37 × 10⁻⁷. That statistic includes the displacement magnitude column as well. The agreement I’m reporting here is for the final nodal displacement components at single precision. I’d need quite different output to check whether the stabilization forces agreed at every increment.

It’s worth looking at T05 in the same report. The largest absolute difference in its displacement CSV was 0.004207. Both cases passed the tolerances I’d set. You’d miss quite a bit by just counting the green ticks.

## A change to the mass matrix while testing surface ties

I [tightened the relative tolerance](https://github.com/ozil111/NovaFEA/commit/1af9e8ad761a21f1d8b3b54fbdd5fe439f9f0429) on a set of modal comparisons with Abaqus from 0.02 to 1e-5. One of the cases that ran into trouble was s42, a model with a tied interface and a perturbed mesh.

To give you an idea of the size of the discrepancy, I went back and looked at the change in NovaFEA’s own results. The third natural frequency in s42 went from 4,349,007.82 Hz to 4,349,069.94 Hz after the fix. That’s a change of about 0.0014%. I doubt I’d have given it much thought if I’d been using the frequencies for a design calculation.

What interested me was why perturbing the mesh made a difference.

My original lumped mass calculation for an eight-node brick took the total element mass ρV and divided it by eight. The current code uses the row sums of the consistent mass matrix. For constant density, the mass assigned to node i works out to ρ∫ Nᵢ dV.

Try both on a rectangular brick and you’ll get exactly the same answer. Move one corner and the determinant of the Jacobian can vary across the element. The eight shape functions can now have different integrals over the volume. Both methods can distribute exactly the same total mass and still give you different natural frequencies. A check on total mass would have missed this.

There are two small unit tests in [the commit](https://github.com/ozil111/NovaFEA/commit/b33e7fd7338633270381b0391f77c12650697fa6). One checks that each node of a regular cube still gets an eighth of the mass. In the other I took a unit cube and moved one corner by 0.08 in x and −0.05 in y. The test has its own implementation of 2 × 2 × 2 Gauss integration and checks the fraction of the mass assigned to each of the eight nodes.

There’s an extra assertion in that test that I quite like. At least one nodal mass has to differ appreciably from an eighth of the total. If someone simplifies the test geometry back to a regular brick, the old code would pass too. I’d like the test to complain if that happens.

All three perturbed meshes [passed the comparison with Abaqus](https://github.com/ozil111/NovaFEA/blob/main/docs/validation/20261124T065621180600Z.md) at the tighter tolerance after the change. The useful thing for me is that I can now check for this particular bug with a single brick, without running Abaqus or even solving an eigenvalue problem.

## How much of this can I leave to AI?

For a change like this, coming up with a mesh that distinguishes the two methods, writing a separate integration routine, checking the output and deciding which regression results should change can easily take longer than editing the solver. Having AI help with that work makes me more inclined to follow up on small discrepancies.

But if the only instruction I give an AI agent is to get s42 passing again, reverting my tolerance change would do the job. I still have to decide what I want the tests to establish. I could replace the entire eigensolver tomorrow and I’d still want to know how the mass of that distorted brick was distributed.

I’d like to rule out as much of that as I can in the design. I call this part of the project [Solid Core](https://github.com/ozil111/NovaFEA/blob/main/docs/design.md). One handy thing I can do now is run the solver with `--explain` and see which formulation it picked and which line of the input deck it came from. I can run that check after a change, and so can the AI working on the code. I’m also experimenting with [Lean 4](https://github.com/ozil111/NovaFEA/blob/main/formal/CONTRACT_INDEX.md) to prove some of the rules in the design.

## Comparing against a physical test

I’ve taken quite a shortcut by using Abaqus as a reference. For T07 I can run the same deck twice and get displacements at exactly the same locations. If I overestimated Young’s modulus in that deck, the two codes could still agree just as well.

Take the free end of the cantilever. U2 is about 4.18 at node 17 and 4.55 at node 18. They’re on the same end face, initially just one unit apart. If a test report gives me “transverse tip displacement”, which value should I compare it with? Was the gauge at the center of the face or on the upper edge? Did the loading fixture allow the end face to rotate as freely as it does in the model? I’d want those details before I tried to interpret a discrepancy in the load-displacement curve.

I think there’s a lot of scope for open-source work here. Today, if someone questions the mass distribution in that brick, I can send them the nodal coordinates and the independent calculation. I’d like to be able to share specimen geometry, material tests, fixture details, gauge locations and raw readings in enough detail for someone to repeat a comparison with their own solver. I’d consider that worth publishing even if they never ran NovaFEA.
