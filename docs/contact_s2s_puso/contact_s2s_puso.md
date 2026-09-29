# A mortar segment-to-segment contact method for large deformation solid mechanics

Michael A. Puso, Tod A. Laursen 

# Abstract

Contact modeling is still one of the most difficult aspects of non-linear implicit structural analysis. Most 3D contact algorithms employed today use node-on-segment approaches for contacting dissimilar meshes. Two pass node-onsegment contact approaches have the well known deficiency of locking due to over-constraint. In this work, we develop and demonstrate a segment-to-segment contact approach based on the mortar method. By eliminating the over-constraint, this method appears to be much more robust than the node-on-segment approach. Furthermore, node-onsegment approaches suffer when individual nodes slide out of contact at contact surface boundaries or when contacting nodes slide from facet to facet. This causes jumps in the contact forces due to the discrete nature of the constraint enforcement and difficulties in convergence for implicit solution techniques. These jumps in forces are avoided in the segment-to-segment approach, since penetration is measured by the occluded weighted volume which varies smoothly with perturbations.

Until now, all mortar schemes have been developed for small deformation/sliding and have mainly been applied on flat surfaces. Here we will present the integration scheme and the linearization approach used for handling the contact surface integrals in the event of large sliding. The schemes are designed to conserve linear momentum and can be applied to arbitrarily curved 3D surfaces. Although expensive, our numerical examples demonstrate that the approach is far more robust than even smoothed node-on-segment contact techniques. That is, problems previously not solvable with node-on-segment can now be solved with our segment-to-segment contact. 2003 Elsevier B.V. All rights reserved.

Keywords: Finite elements; Mortar method; Contact; Large deformation

# 1. Introduction

The simulation of mechanically contacting surfaces, which interact via unilateral constraints, is still one of the most challenging tasks in computational mechanics. The most prominent algorithm for doing flexible body contact problems where there is large sliding is the node-on-segment contact algorithms developed by Hallquist [[1]](#ref-1). The node-on-segment approach enforces contact using collocation such that nodes on the ''slave side'' must not penetrate their opposing ''master side'' segments (facets). This can be done in a single pass algorithm such that only the nodes on the slave side are considered and nodes on the master side are free to penetrate the slave side. Because the single pass method does not solve the contact patch test [[2]](#ref-2), it is typically not applied when flexible bodies are contacting. The two pass method is most often chosen for flexible body contact, since it will solve the patch test in 2D and certain 3D mesh configurations with sufficient symmetry for low order elements such as bilinear quadrilateral and trilinear hexahedral element meshes. The two pass method precludes penetration of the slave side nodes into the master side segments and master side nodes into the slave side segments. For higher order elements such as quadratics, the two pass algorithm is not as effective since it no longer satisfies patch tests. Although this node-on-segment method has solved many problems, as many analysts would attest, the method is still not very robust. This lack of robustness is particularly evident when implicit solution procedures are used to solve the non-linear equations.

The four main numerical issues that affect the robustness of the two pass node-on-segment approach are listed as follows:

1. Locking or over-constraint.
2. Non-smooth contact surfaces cause jumps in contact forces when slave nodes slide between adjacent master segments.
3. The discrete constraints cause jumps when slave nodes slide off the boundaries of the master surface. This even occurs for flat surfaces.
4. Inequality equations determine active and inactive constraints (e.g. gaps opening and closing, non-tensile contact pressures etc.).

The proposed segment-to-segment approach deals with the first three issues listed above. The fourth issue is still open and many computational approaches in mathematical programming have been put forth for handling inequality constraints within the context of contact. Here, an augmented Lagrange approach was applied for handling the inequality constraints in the solution of the contact problems demonstrated in Section 5. It is seen from these numerical examples that the proposed method appears to be quite successful in dealing with the first three issues.

Issues one through three, as they pertain to two pass node-on-segment, may be further elaborated to help establish the need for the methods we propose. First, in general, the two pass node to surface approaches are prone to ''lock''. It is straightforward to show that the method precludes a given line of nodes in contact from curving (bending) as shown in Fig. 4 when all constraints are active due to sufficiently high pressures. The two pass method fails the Babuska–Brezzi condition [[3]](#ref-3) and ill conditioning and poor convergence behavior are typical manifestations of the over-constraint as will be demonstrated in numerical examples.

Next, in the typical node-on-segment approach, the measure of penetration is given by the slave node gap which is computed by the closest point projection of the slave node onto the segmented master surface. For frictionless contact, the contact force is then chosen to be coaxial with the master segment normal computed at the closest point. Consequently, the non-smooth surface of the low order elements causes jumps in the contact force on the slave node as it transitions from one master segment to the adjacent segment (Fig. 1). These jumps in forces can cause spurious chatter as two contact surfaces slide relative to each other and convergence difficulties are often encountered. Contact surface smoothing methods for 2D [[4,5]](#ref-4) and for 3D

![](_page_2_Picture_2.jpeg)

Fig. 1. Segments (facets) $j-1$, $j$ and $j+1$ meet at node A. Contact forces jump since the normal $n_J$ on segment j is not equal to the normal $n_{j+1}$ on segment $j+1$ along common edge. An average vertex normal $v_A$ can be computed from n$_{j}$ and $n_{j+1}$.

[[6–8]](#ref-6) smoothly interpolate the opposing surfaces eliminating this non-smooth behavior, but are considerably more complicated than the classical node-on-segment approach.

Finally, when slave nodes reach the end of a defined master surface and slide off, a jump in the contact force typically occurs (c.f. Example problem 4). This jump is non-physical and often results in convergence difficulties. Contact surface smoothing does nothing to improve this pathology.

Node-on-segment approaches use collocation to integrate the contact virtual work such that no explicit representation of contact pressure is involved, just contact forces. By contrast, methods that integrate the contact virtual work using numerical quadrature employ some interpolated contact pressure. Here, as in [[9]](#ref-9), these methods will be denoted as segment-to-segment approaches since they effectively project a segment on one side of the contact surface onto an adjacent segment of opposing side. A number of different approaches have been employed and several of the more notable are mentioned. For the most part, the methods differ in the way they interpolate the contact pressure and how they formulate the projection. The first instances of segment-to-segment approaches were seen in [[2,10,11]](#ref-2) and were implemented as penalty methods. These were presented for the 2D cases and were not always stable in their Lagrange multiplier implementations. The mortar methods originally proposed in [[12]](#ref-12) for mesh tying, will not lock since they are LBB stable [[3]](#ref-3). Several versions of the mortar method have been adapted to handle the contact problem [[13–15]](#ref-13) but so far all these methods have only consider two-dimensional linear kinematics, which significantly simplifies the development of the contact formulation. In this work, we describe a mortar version of segment-to-segment contact developed for 3D, large deformation kinematics. Mortar methods are biased, single pass like methods, since they use the slave side contact surface mesh to define the interpolation for the Lagrange multiplier fields. Unlike the single pass node-on-segment contact, single pass mortar methods satisfy the contact patch tests by design. Unbiased contact algorithms are typically preferred for a variety of reasons. Nonetheless, it is contended that the robustness of this mortar contact implementation overrides most of the criticisms of a single pass method. Furthermore, the examples in Section 5 demonstrate that the bias has a relatively small effect on the resulting forces and stresses when both the slave and master side meshes are sufficiently fine. It appears for many problems, this choice of the requisite mesh gradation for the slave and master side necessary to avoid biased results is not overly difficult. Finally, the segmentto-segment methods [[2,10,11,13–15]](#ref-2) and the large deformation version presented here are applicable, with some modification, to higher order element (e.g. quadratics) contact.

The following is an outline for this paper. Section 2 introduces the notation used throughout this manuscript and presents the discrete forms of the contact constraint definitions, the virtual work for the segment-on-segment approach and issues regarding momentum conservation. Section 3 describes the numerical integration scheme used for evaluation of the discrete forms introduced in Section 2. It is demonstrated that by construction, the numerical integration scheme conserves linear momentum. Section 4 shows some of the details involved with linearization. In Section 5, numerical examples are presented which demonstrate the robustness of the proposed scheme.

# 2. Contact mechanics for segment-to-segment approach

The precise discrete forms for the contact constraints and virtual work within the proposed segment-to-segment context are given in this section. For conciseness, only two contacting bodies will be considered throughout the presentation. Finally, is shown that linear momentum conservation places certain restrictions on the numerical integration of the contact integrals.

### 2.1. Contact constraint conditions

The motion of two bodies with reference placement  $\Omega^i$  (i=1,2) is characterized by the deformations  $\varphi^i:\Omega^i[0,T]\to\mathbb{R}^3$ . Material particles of each solid are identified with the reference coordinate  $X^i\in\Omega^i$ , and we let  $x^i=\varphi^i(X^i,t)$  be the current placement of these material particles  $X^i$  at time  $t\in[0,T]$ . The portion of the boundary in contact is given by  $\gamma_c$  where  $\gamma_c=\gamma^1\cap\gamma^2$  and  $\gamma^i=\varphi^i(\partial\Omega^i)$ . In the finite element discrete form, the spatial configuration of the surface mesh can be parameterized via the appropriate node numbering in the following way
$$
\mathbf{x}^{i} = \sum_{A=1}^{n^{i}} N_{A}^{i}(\boldsymbol{\xi}^{i}) \mathbf{x}_{A}^{i} \quad \text{where} \quad \mathbf{x}^{i}, \mathbf{x}_{A}^{i} \in \boldsymbol{\gamma}^{i}, \tag{1}
$$
where  $n^i$  are the number of nodes defined on the surface mesh of  $\gamma^i$  and the shape functions  $N_A^i: \xi^i \in \Box \to \mathbb{R}$  considered here are bilinear for trilinear hexahedral meshes and/or triangular for tetrahedral meshes. It will be convenient to define a vector of contact surface nodal coordinates  $\Phi$  as follows:

$$
\mathbf{\Phi} = \begin{cases} x_1^1 \\ \vdots \\ x_{n^1}^1 \\ x_1^2 \\ \vdots \\ x_{n^2}^2 \end{cases}. \tag{2}
$$

The contact gap g is the measure used to detect penetration and the contact pressure p is assumed compressive in the absence of cohesion such that the Kuhn Tucker conditions for normal contact read

$$
g \le 0 \quad \text{kinematic constraint,} \\
p \ge 0 \quad \text{kinetic constraint,} \\
pg = 0 \quad \text{complementary condition.} \tag{3}
$$


The typical gap function used in the node-on-segment approach is defined by the signed closest point distance of a slave node to the master side surface and is hence defined discretely. Furthermore, the discrete

gap measure avoids any reference to contact area such that p in (3) is actually the magnitude of a force in lieu of a pressure. In this segment-to-segment approach, the contact complementary condition (3)<sub>3</sub> can be stated in an integral form over the surfaces as

$$
\int_{\gamma} p \mathbf{v} \cdot \left[ \mathbf{x}^{1}(\tilde{\boldsymbol{\xi}}^{1}) - \mathbf{x}^{2}(\tilde{\boldsymbol{\xi}}^{2}) \right] d\gamma = 0 \quad \text{where} \quad \gamma = \gamma(\boldsymbol{\xi}, \boldsymbol{\Phi}), \quad \tilde{\boldsymbol{\xi}}^{i} : \gamma \to \{\boldsymbol{\xi}^{i} | \boldsymbol{\xi}^{i} \in \square\}, \tag{4}
$$

p is the contact pressure and v is a contact normal to be defined.

The surface  $\gamma = \gamma(\xi, \Phi)$  is a specifically defined surface for integration formed from the nodal coordinates  $x_A^i$  and parameterized, piecewise, by  $\xi \in \square$ . The mapping  $\tilde{\xi}^i : \gamma \to \square$  in (4) is used to map points on the "intermediate" surface  $\gamma$  back to the parent domains  $\xi^i$  defined by (1). The definition of  $\gamma$  is not unique. In the 2D segment-to-segment formulations [[2,10,11]](#ref-2),  $\gamma$  is computed by some averaging of the meshes on  $\gamma^1$  and  $\gamma^2$  whereas in [[15]](#ref-15), a separate mesh is supplied by the analyst to define  $\gamma$  for small displacement contact. The typical mortar method description specifies that the non-mortar (slave) surface is specified as  $\gamma^1$  such that  $\gamma \equiv \gamma^1$  and  $\gamma^2$  is the mortar (master) surface. In that context, the variable of integration is  $x^1$  and  $\xi = \xi^1$ . The extension to 3D curved surfaces is not so simple. In the proposed implementation, we instead assume that  $\gamma \approx \gamma^1$ , such that  $\gamma$  is composed of piecewise flat segments based on the non-mortar segments. The exact definition for  $\gamma$  and the mapping  $\tilde{\xi}^i$  is given in Section 3.

In the mortar method, the pressure p is typically defined over the non-mortar side with an equivalent discretization

$$
p = \sum_{A=1}^{n^1} N_A^1(\xi^1) p_A, \tag{5}
$$

although a number of other interpolations schemes have been used. To put it simply, the key to this interpolation is that it accommodates a stable solution since it enforces an appropriate number of constraints  $n^1$ . By contrast, the two pass node-on-segment approach has  $n^1 + n^2$  constraints and is over-constrained. Although not done in this work, mortar methods will often modify (5) by employing constant pressure interpolation on the outer segments of the contact surface definition in the event that additional constraints (other contact surface definitions, mesh tying, boundary conditions etc.) are applied to these "cross point" nodes to avoid potential over constraint.

The definition for the contact normal is not unique. Here a nodally averaged normal  $v_A$  is employed (c.f. Fig. 1 and Appendix A) since it was found to provide smoother behavior when sliding occurred between contacting curved surfaces. Substitution of (1) and (5) into (4) yields the discrete form of the Kuhn Tucker conditions for non-mortar nodes A

$$
g_A \le 0, \quad p_A \ge 0, \quad p_A g_A = 0 \quad \forall A = 1, n^1 \\
\text{where} \quad g_A = \mathbf{v}_A \cdot \mathbf{g}_A \quad \text{(no sum over } A\text{) and} \\
\mathbf{g}_{A} = \sum_{B,C}^{n^{1},n^{2}} \int_{\gamma} \left[ N_{A}^{1}(\tilde{\xi}^{1}) N_{B}^{1}(\tilde{\xi}^{1}) \mathbf{x}_{B}^{1} - N_{A}^{1}(\tilde{\xi}^{1}) N_{C}^{2}(\tilde{\xi}^{2}) \mathbf{x}_{C}^{2} \right] d\gamma. \tag{6}
$$


### 2.2. Contact virtual work

The potential energy of the contact constraints  $\Pi_c$  is given by

$$
\Pi_{c} = \sum_{A=1}^{n^{1}} p_{A} g_{A}. \tag{7}
$$

Taking the variation of (7) with respect to displacement

$$
\delta \mathbf{\Phi} \cdot \mathbf{F} = \sum_{A=1}^{n^1} p_A \delta g_A \tag{8}
$$

yields the explicit representation for the nodal forces F where  $\delta \Phi$  is the variation of (2). As seen in (6), the variation  $\delta g_A$  requires the variation  $\delta g_A$ 

$$
\delta g_A = \mathbf{v}_A \cdot \delta \mathbf{g}_A + \mathbf{g}_A \cdot \delta \mathbf{v}_A \quad \text{(no sum over A)} \tag{9}
$$

which is complicated by the derivatives of  $\tilde{\xi}^i$ . Consequently only a portion  $\delta \bar{g}_A$  of  $\delta g_A$  is used to compute the force in (8)

$$
\delta \bar{\mathbf{g}}_{A} = \sum_{B,C}^{n^{1},n^{2}} \int_{\gamma} \left[ N_{A}^{1}(\tilde{\boldsymbol{\xi}}^{1}) N_{B}^{1}(\tilde{\boldsymbol{\xi}}^{1}) \delta \mathbf{x}_{B}^{1} - N_{A}^{1}(\tilde{\boldsymbol{\xi}}^{1}) N_{C}^{2}(\tilde{\boldsymbol{\xi}}^{2}) \delta \mathbf{x}_{C}^{2} \right] d\gamma. \tag{10}
$$

Nonetheless, the exact first derivative of  $g_A$  still needs to be calculated for the exact linearization of the penalty version of the method to compute the stiffness as seen in Section 4. Eqs. (6) and (10) are used in (9) and neglecting  $g_A$  (since  $g_A \approx 0$ $^{1}$) vields the equations used to compute the contact forces

$$
\delta \mathbf{\Phi} \cdot \mathbf{F} = \sum_{A=1}^{n^{1}} p_{A} \mathbf{v}_{A} \cdot \sum_{B,C}^{n^{1},n^{2}} \int_{\gamma} \left[ N_{A}^{1}(\tilde{\xi}^{1}) N_{B}^{1}(\tilde{\xi}^{1}) \delta \mathbf{x}_{B}^{1} - N_{A}^{1}(\tilde{\xi}^{1}) N_{C}^{2}(\tilde{\xi}^{2}) \delta \mathbf{x}_{C}^{2} \right] d\gamma. \tag{11}
$$

The resulting stiffness matrix using (11) is non-symmetric. Symmetry is recovered in the limit of infinites-mally small sliding. In view of (11), the contact force on node B on side i due to pressure  $p_A$  can be written

$$
\boldsymbol{f}_{AB}^{i} = p_{A} \boldsymbol{v}_{A} n_{AB}^{i}, \tag{12}
$$

where

$$
n_{AB}^{i} = \int_{\gamma} N_{A}^{1}(\tilde{\xi}^{1}) N_{B}^{i}(\tilde{\xi}^{i}) \,\mathrm{d}\gamma. \tag{13}
$$

$^{1}$ This assumption sacrifices angular momentum conservation in general. As surfaces become flat or conforming  $g_A \to 0$  such that angular momentum conservation is recovered.

### 2.3. Momentum conservation

Satisfaction of linear momentum is demonstrated by substituting  $\delta x_A^i = a$  into the virtual work expression (11) and using (12)

$$
\delta \mathbf{\Phi} \cdot \mathbf{F} = \sum_{A=1}^{n^{1}} p_{A} \mathbf{v}_{A} \cdot \mathbf{a} \sum_{B,C}^{n^{1},n^{2}} \int_{\gamma} \left[ N_{A}^{1}(\tilde{\boldsymbol{\xi}}^{1}) N_{B}^{1}(\tilde{\boldsymbol{\xi}}^{1}) - N_{A}^{1}(\tilde{\boldsymbol{\xi}}^{1}) N_{C}^{2}(\tilde{\boldsymbol{\xi}}^{2}) \right] d\gamma \\
= -\mathbf{a} \cdot (\mathbf{F}^{1} - \mathbf{F}^{2}) \quad \text{where} \quad \mathbf{F}^{i} = \sum_{A,B}^{n^{1},n^{i}} \mathbf{f}_{AB}^{i} = 0, \tag{14}
$$

where the last line follows from incorporation of  $\sum_{A=1}^{n^i} N_A^i = 1$  into the first line. Since  $\boldsymbol{a}$  is arbitrary, the expression can only be true if the interface forces are equivalent ( $\boldsymbol{F}^1 = \boldsymbol{F}^2$ ). Exact linear momentum conservation requires that the contact weight functions exactly satisfy the consistency condition

![](_page_6_Picture_2.jpeg)

Fig. 2. Interfacing meshes such that segment k overlaps l. The domain of overlap shown symbolically as the shaded portion, can have a complicated shape.

$$
\sum_{B,C}^{n^1,n^2} (n_{AB}^1 - n_{AC}^2) = 0 \quad \forall A = 1, n^1.
\tag{15}
$$

Of course (15) is satisfied when the integration in (13) is exact. On the other hand, with trilinear hexahedrals exact integration is not easily achieved since the bilinear shape functions of the segments need to be integrated over arbitrarily shaped domains (Fig. 2). For interfaces that are comprised exclusively of linear tetraheda, exact integration is more readily achieved but lower integration rules may be desired for efficiency. The appropriate numerical integration technique guaranteeing (15) is presented in Section 3.

It can be shown that angular momentum conservation requires that the  $\mathbf{g}_A$  term be retained in (9) when applied to the virtual work. Nonetheless, as surfaces become flat or conforming  $\mathbf{g}_A \to 0$  such that angular momentum conservation is recovered.

# 3. Numerical integration

This section focuses on the numerical integration technique used for computing the contact weights in (13) and the satisfaction of the consistency condition (15) for conservation of linear momentum.

## 3.1. Algorithm

The proposed scheme is valid for meshes formed by linear tetrahedrals and/or trilinear hexahedrals. Some modification would be required for higher order elements. To integrate (13), the required overlap of shape function A defined over non-mortar segment k and shape function B defined over segment $l$ needs to be identified (Fig. 2). This is most easily performed by approximating segment k by a flat segment $\tilde{k}$ using the segment normal at the center of k. This segment represents the surface of integration  $\gamma$  as defined in (4). For each non-mortar segment k, the local node set  $\mathscr{S}^1(k)$  defines the segment surface of k via the interpolation  $x_h^1 = \sum_{B \in \mathscr{S}^1(k)} N_B^1(\xi^1) x_B^1$ . Interpolations for  $N_B$  are linear and bilinear for tetrahedrals and

![](_page_7_Picture_2.jpeg)

Fig. 3. (a) Mortar segment l, non-mortar segment k and plane p formed from the center point and normal p of k. (b) Facet  $\tilde{k}$  and  $\tilde{l}$  formed by projecting k and l onto plane. (c) Polygon formed from clipping algorithm. (d) Discretization of polygon into  $n_p$  triangular pallets.

hexahedral meshes respectively. For mortar segment l, the local node set  $\mathscr{S}^2(l)$  defines the segment surface via  $\mathbf{x}_h^2 = \sum_{B \in \mathscr{S}^2(l)} N_B^2(\boldsymbol{\xi}^2) \mathbf{x}_B^2$ . The following details the proposed numerical integration algorithm (refer to Fig. 3)

1. Loop over non-mortar side elements k=1,  $n_s^1$  (# of segments on non-mortar side).
  - (a) Form plane p from the normal n and point  $x_0$  at the geometric center of element k.
  - (b) Compute points  $\tilde{x}_A^1$  by projecting facet k nodes onto plane p to form facet  $\tilde{k}$  (see also Appendix B). Facet  $\tilde{k}$  admits the parameterization

$$
\tilde{\mathbf{x}}^1 = \sum_{A \in \mathscr{S}^1(k)} N_A^1(\boldsymbol{\xi}^1) \tilde{\mathbf{x}}_A^1. \tag{16}
$$

- (c) Loop over mortar side elements  $l = 1, n_s^2$  (# of segments on mortar side).
  - (i) Perform rough screen to determine if facet l is close to facet k.
  - (ii) If l "far" from k, go to top of mortar element loop and increment l.
  - (iii) Compute points  $\tilde{x}_A^2$  by projecting facet l nodes onto plane p to form facet  $\tilde{l}$ . Facet  $\tilde{l}$  admits the parameterization

$$
\tilde{\mathbf{x}}^2 = \sum_{A \in \mathscr{S}^2(I)} N_A^2(\xi^2) \tilde{\mathbf{x}}_A^2. \tag{17}
$$

  - (iv) Use a clipping algorithm [[16]](#ref-16) to form polygon formed by  $\tilde{k} \cap \tilde{l}$  (Fig. 3(b) and (c)).
  - (v) Locate geometric center of polygon and divide polygon into  $n_p$  triangular pallets (Fig. 3(d)). Each triangle p is parameterized by its vertices  $\mathbf{x}_{I,p}(I=1,3)$  and triangular shape functions  $N_I$  within the parent domain  $\boldsymbol{\xi} = \left[\xi_1, \xi_2\right]^T$  as

$$
x_p = \sum_{I=1}^{3} N_I(\xi) x_{I,p}, \tag{18}
$$

where  $N_1 = \xi_1, N_2 = \xi_2, N_3 = 1 - \xi_1 - \xi_2$ . The segment in Eq. (18) represents the parameterized form for  $\gamma = \gamma(\xi, \Phi)$  in (4).

- (vi) Use Gauss-Radau rules [[17]](#ref-17) to locate ng Gauss points  $\xi_g$  and integration weights  $w_g$  for each triangular pallet.
- (vii) To compute  $\xi_g^1$  and  $\xi_g^2$  from  $x_p(\xi_g) \in \gamma$ , the inverse mapping in (4<sub>3</sub>) is defined by equating (16), (17) with (18)$^{2}$

$$
\mathbf{x}_p(\boldsymbol{\xi}_g) = \tilde{\mathbf{x}}^i(\boldsymbol{\xi}_g^i). \tag{19}
$$

(viii) Compute contribution  $n_{AB(k,l)}^{1,p}$  and  $n_{AC(k,l)}^{2,p}$  over pallet p for i=1,2 for all  $A,B\in \mathscr{S}^1(k)$  and  $C\in \mathscr{S}^2(l)$ 

$$
n_{AB(k,l)}^{1,p} = A^p \sum_{g=1}^{ng} w_g N_A^1(\xi_g^1) N_B^1(\xi_g^1), \tag{20}
$$

$$
n_{AC(k,l)}^{2,p} = A^p \sum_{g=1}^{ng} w_g N_A^1(\xi_g^1) N_C^2(\xi_g^2), \tag{21}
$$

where  $A^p$  is the pallet area calculated from (18).

(ix) Assemble contribution  $n_{AB(k,l)}^{i,p}$  into coefficient  $n_{AB}^{i}$  by summing contributions over all pallets for all  $A, B \in \mathscr{S}^1(k)$  and  $C \in \mathscr{S}^2(l)$ 

$$
n_{AB}^{1} = n_{AB}^{1} + \sum_{p=1}^{n_{p}} n_{AB(k,l)}^{1,p}, \qquad n_{AC}^{2} = n_{AC}^{2} + \sum_{p=1}^{n_{p}} n_{AC(k,l)}^{2,p}.
\tag{22}
$$

- (d) End loop over mortar side elements.
2. End loop over non-mortar side elements.

The above algorithm relies on the fact that the segments must be convex. If k is convex and not overly warped,  $\tilde{k}$  will be convex. If the normals for non-mortar and mortar segments k and l are relatively close, the projected mortar segment  $\tilde{l}$  will be convex. Consequently, the polygon  $\tilde{k} \cap \tilde{l}$  will be convex and the intersection polygon (Fig. 3(c) and (d)) will have a geometric center located in the polygon. This facilitates the triangularization of the polygon for numerical integration and the inverse mappings in step (c) above.

For interfaces that are exclusively made up of linear tetrahedra, the integrals in (20), (21) are quadratic in x such that at least three point triangular integration [[17]](#ref-17) is necessary over each pallet to exactly integrate (20) and (21). To solve the patch test exactly, only linear accuracy is necessary in (20) and (21) $^{3}$ such that only one point triangular integration is required.

Where there are trilinear hexahedra on the interface, the inverse mappings  $\tilde{\xi}^i: x_p \to \square$  are rational polynomial functions in general such that exact integration (20) and (21) is not achieved with a standard triangular Gauss integration scheme. If the element segments/facets on sides 1 and 2 are flat and not warped (i.e. they are parallelograms), then the inverse mapping is linear and the arguments in (20), (21) are quartic in  $\xi$  requiring at least six or seven point integration [[17]](#ref-17). To solve the patch test exactly with parallelogram segments, quadratic accuracy is necessary such that at least three point integration is required. A scheme that exactly passes the patch test when the segments are warped yet planar (non-parallelogram) and satisfies exact linear momentum conservation has been devised but is more complicated. Here, seven point

integration was used for most example problems and appears to be more than sufficient when compared to higher order 9 and 13 point schemes. Nevertheless, the choice of integration rule is somewhat problem dependent.

$^{2}$ As mentioned in the following discussion,  $\tilde{k}$  and  $\tilde{l}$  are assumed convex such that the inverse exists.

$^{3}$ Patch test satisfaction only requires that  $\int_{\gamma} N_A^1 d\gamma$  be integrated exactly.

## 3.2. Linear momentum conservation

The proposed algorithm will *exactly* conserve linear momentum through satisfaction of (15). This is achieved by requiring equivalent numerical integration of the polygons and pallets formed by the intersecting mortar and non-mortar sides. Referring to (20) and (21) and applying the identity  $\sum_{B \in \mathscr{S}^i(m)} N_B^i = 1$  yields

$$
\sum_{B \in \mathscr{S}^1(k), C \in \mathscr{S}^2(l)} \left[ n_{AB(k,l)}^{1,p} - n_{AC(k,l)}^{2,p} \right] = A^p \sum_{g=1}^{ng} w_g N_A^1(\xi_g^1) - A^p \sum_{g=1}^{ng} w_g N_A^1(\xi_g^1) = 0.
\tag{23}
$$

Since this is true for arbitrary A and p, (15) is satisfied for the entire interface. If the non-mortar side is integrated independently of the mortar side, exact linear momentum will not necessarily follow in general.

# 4. Linearization of contact forces

This section presents an overview of the linearization of the contact force (12). In particular, the focus will be on the penalty implementation such that nodal pressure  $p_A$  is given by

$$
p_A = \kappa \mathbf{g}_A \cdot \mathbf{v}_A, \tag{24}
$$

where  $\kappa$  is the penalty parameter. From this presentation, extension to Lagrange multiplier and augmented Lagrange multiplier implementations will be clear. In fact, the linearization of the penalty form is somewhat more complicated. Furthermore, the presentation focuses on quadrilateral segments; modifications for triangle segments follow readily.

The linearization of (12) begins

$$
\Delta \mathbf{f}_{AB}^{i} = \kappa n_{AB}^{i}(\mathbf{v}_{A} \otimes \mathbf{v}_{A}) \Delta \mathbf{g}_{A} + n_{AB}^{i}(p_{A}\mathbf{I} + \mathbf{v}_{A} \otimes \mathbf{g}_{A}) \Delta \mathbf{v}_{A} + p_{A}\mathbf{v}_{A} \Delta n_{AB}^{i}, \tag{25}
$$

where no sum over A is applied. Using (13) in the definition of the gap (6) and linearizing yields

$$
\Delta \mathbf{g}_{A} = \sum_{B,C}^{n^{1},n^{2}} \left[ n_{AB}^{1} \Delta \mathbf{x}_{B}^{1} - n_{AC}^{2} \Delta \mathbf{x}_{C}^{2} + \Delta n_{AB}^{1} \mathbf{x}_{B}^{1} - \Delta n_{AC}^{2} \mathbf{x}_{C}^{2} \right]. \tag{26}
$$

The linearization of  $v_A$  is straightforward and is presented in Appendix A. With  $\Delta v_A$  in hand, it is then clear from (25) and (26) that the linearization of  $n_{AB}^i$  completes the process. The linearization is expedited by exploiting the discrete partitions of  $n_{AB(k,l)}^{i,p}$  over pallets (22) such that

$$
\Delta n_{AB}^{i} = \sum_{k,l}^{n_{s}^{i}, n_{s}^{2}} \sum_{p=1}^{n_{p}} \Delta n_{AB(k,l)}^{i,p}, \tag{27}
$$

where (k, l) are the overlapping non-mortar and mortar segments as described in the Section 3.1. To be brief, the (k, l) subscripts are dropped in what follows with the understanding that each pallet contribution  $n_{AB}^{i,p}$  must ultimately be assembled via (22). Using  $\xi$  as the variable of integration, the linearization of  $n_{AB}^{i,p}$  proceeds

$$
\Delta n_{AB}^{i,p} = \Delta \int_{\xi^{p} \in \Box} N_{A}^{1}(\tilde{\xi}^{1}) N_{B}^{i}(\tilde{\xi}^{i}) A^{p} \, \mathrm{d}\xi = \sum_{g=1}^{ng} \left[ \Delta N_{A}^{1}(\xi_{g}^{1}) N_{B}^{i}(\xi_{g}^{i}) + N_{A}^{1}(\xi_{g}^{1}) \Delta N_{B}^{i}(\xi_{g}^{i}) \right] w_{g} A^{p} + n_{AB}^{i,p} \Delta A^{p} / A^{p}, \tag{28}
$$

where, again, the  $\xi_g^i$  are the local coordinates. To complete (28), the linearizations  $\Delta N_A^i$  and  $\Delta A^p$  are required. To accomplish this, the different parameterizations over the pallet are equated as in (19)

$$
\sum_{I=1}^{3} N_I(\xi) \mathbf{x}_{I,p} = \sum_{A=1}^{4} N_A^i(\xi^i) \tilde{\mathbf{x}}_A^i, \tag{29}
$$

where local node numbering A = 1,4 is used. Taking the directional derivative of (29) gives

$$
\sum_{I=1}^{3} N_I(\xi) \Delta \mathbf{x}_{I,p} = \tilde{\tau}_{\alpha}^i \Delta \xi^{i,\alpha} + \sum_{A=1}^{4} N_A^i(\xi^i) \Delta \tilde{\mathbf{x}}_A^i, \tag{30}
$$

where  $\tilde{\tau}^i_{\alpha}$  denotes the covariant basis at  $\xi^i$  associated with the flat plane in the  $\alpha=1,2$  direction, obtained by taking the partial derivative of (16) or (17) in the direction of coordinate  $\xi^{i,\alpha}$ . In (30) and what follows, the sum over the direction  $\alpha$  (or  $\beta$ ) is implied. Rearrangement of (30) to solve for the  $\Delta \xi^{i,\alpha}$  gives for each surface i

$$
\Delta \xi^{i,\alpha} = {}^{i}\tilde{m}^{\alpha\beta}\tilde{\tau}^{i}_{\beta} \cdot \left[ \sum_{I=1}^{3} N_{I}(\xi) \Delta \mathbf{x}_{I,p} - \sum_{A=1}^{4} N_{A}^{i}(\xi^{i}) \Delta \tilde{\mathbf{x}}_{A}^{i} \right], \tag{31}
$$

where  ${}^{i}\tilde{m}^{\alpha,\beta}$  is the (dual) metric associated with the  $\tau_{\alpha}^{i}$  basis. In other words, we may invert a 2×2 system to determine the directional derivative of  $\xi^{i}$ . With this expression in hand, the variation of a shape functions evaluated at  $\xi_{g}$  in (28) can be written as

$$
\Delta N_C^i(\xi_g^i) = N_{C,\alpha}^i(\xi_g^i)^i \tilde{m}^{\alpha\beta} \tilde{\tau}_{\beta}^i \cdot \left[ \sum_{I=1}^3 N_I(\xi_g) \Delta x_{I,p} - \sum_{A=1}^4 N_A^i(\xi_g^i) \Delta \tilde{x}_A^i \right]. \tag{32}
$$

This gives the required directional derivative in terms of the variations of the triangle vertices (the  $x_{I,p}$ ) and the projected facet nodes (the  $\tilde{x}_A^i$ ). To assemble the required stiffness, however, one needs to write the directional derivative in terms of the facet nodes directly. Calculation of these directional derivatives is outlined in Appendix B; here these relationships are indicated schematically via

$$
\left\{ \begin{array}{l} \Delta x_{1,p} \\ \Delta x_{2,p} \\ \Delta x_{3,p} \end{array} \right\} = \mathbf{D}_{p} \Delta \mathbf{\Phi}_{kl}, \quad \left\{ \begin{array}{l} \Delta \tilde{\mathbf{x}}_{1}^{i} \\ \Delta \tilde{\mathbf{x}}_{2}^{i} \\ \Delta \tilde{\mathbf{x}}_{3}^{i} \\ \Delta \tilde{\mathbf{x}}_{4}^{i} \end{array} \right\} = \mathbf{E}^{i} \Delta \mathbf{\Phi}_{kl} \quad \text{and} \quad \Delta \mathbf{\Phi}_{kl} = \left\{ \begin{array}{l} \Delta x_{1}^{1} \\ \vdots \\ \Delta x_{4}^{1} \\ \Delta x_{1}^{2} \\ \vdots \\ \Delta x_{4}^{2} \end{array} \right\}, \tag{33}
$$

where  $\mathbf{D}_p$  is a 9×24 matrix,  $\mathbf{E}^i$  is a 12×24 matrix and  $\Delta \mathbf{\Phi}_{kl}$  is the 24-vector of locally numbered incremental displacements of the overlapping non-mortar and mortar segments (k, l) that define the polygon containing pallet p. These operators are useful in deriving a matrix-vector version of (32), which will be expressed in terms of 24-vectors  $\mathbf{P}_C^{i,p}$ , i=1,2 and  $C=1,\ldots,4$ . Examination of (32) and (33) will show that

$$
\Delta N_C^i(\boldsymbol{\xi}_g^i) = \boldsymbol{P}_C^{i,p^{\mathrm{T}}}(\boldsymbol{\xi}_g^i) \Delta \boldsymbol{\Phi}_{kl} \quad \text{where} \quad \boldsymbol{P}_C^{i,p}(\boldsymbol{\xi}_g^i) = N_{C,\alpha}^{i} \tilde{m}^{\alpha\beta} (\boldsymbol{T}_\beta^{i,p} - \widetilde{\boldsymbol{T}}_\beta^i)
\tag{34}
$$

and with the 24-vectors  $T^{i,p}_{\beta}$  and  $\widetilde{T}^{i}_{\beta}$  defined

$$
\boldsymbol{T}_{\beta}^{i,p} = \boldsymbol{D}_{p}^{\mathrm{T}} \begin{cases} N_{1}(\boldsymbol{\xi}_{g}) \tilde{\boldsymbol{\tau}}_{\beta}^{i} \\ N_{2}(\boldsymbol{\xi}_{g}) \tilde{\boldsymbol{\tau}}_{\beta}^{i} \\ N_{3}(\boldsymbol{\xi}_{g}) \tilde{\boldsymbol{\tau}}_{\beta}^{i} \end{cases} \quad \text{and} \quad \tilde{\boldsymbol{T}}_{\beta}^{i} = \boldsymbol{E}^{i^{\mathrm{T}}} \begin{cases} N_{1}^{i}(\boldsymbol{\xi}_{g}^{i}) \tilde{\boldsymbol{\tau}}_{\beta}^{i} \\ N_{2}(\boldsymbol{\xi}_{g}^{i}) \tilde{\boldsymbol{\tau}}_{\beta}^{i} \\ N_{3}(\boldsymbol{\xi}_{g}^{i}) \tilde{\boldsymbol{\tau}}_{\beta}^{i} \\ N_{4}(\boldsymbol{\xi}_{g}^{i}) \tilde{\boldsymbol{\tau}}_{\beta}^{i} \end{cases}.
\tag{35}
$$

Also required for the calculation of (28) is the variation of the facet pallet area,  $\Delta A^p$ . The area of the pallet triangle is given by

$$
A^{p} = 1/2 \| (\mathbf{x}_{3,p} - \mathbf{x}_{1,p}) \times (\mathbf{x}_{2,p} - \mathbf{x}_{1,p}) \|
\tag{36}
$$

which is readily differentiated to obtain

$$
\Delta A^{p} = 1/2\mathbf{n} \cdot \left[ (\Delta \mathbf{x}_{3,p} - \Delta \mathbf{x}_{1,p}) \times (\mathbf{x}_{2,p} - \mathbf{x}_{1,p}) + (\mathbf{x}_{3,p} - \mathbf{x}_{1,p}) \times (\Delta \mathbf{x}_{2,p} - \Delta \mathbf{x}_{1,p}) \right], \tag{37}
$$

where n is the unit normal to the projection plane p (Fig. 3) formed by non-mortar segment k. Using the identity (A.6) and the definition for  $\Delta x_{I,p}$  in (33) along with some algebra defines a 9-vector J which provides a matrix form for  $\Delta A^p/A^p$  i.e.

$$
\Delta A^p / A^p = \boldsymbol{J}_p^{\mathrm{T}} \boldsymbol{D}_p \Delta \boldsymbol{\Phi}_{kl}. \tag{38}
$$

Eq. (28) can now be written in matrix form using (34) and (38)

$$
\Delta n_{AB}^{i,p} = \mathbf{P}_{AB}^{i,p} \Delta \mathbf{\Phi}_{kl}, \tag{39}
$$

where  $P_{AB}^{i,p}$  is the 24-vector defined

$$
\boldsymbol{P}_{AB}^{i,p} = \sum_{g=1}^{ng} \left[ N_B^i(\boldsymbol{\xi}_g^i) \boldsymbol{P}_A^{1,p}(\boldsymbol{\xi}_g^1) + N_A^1(\boldsymbol{\xi}_g^1) \boldsymbol{P}_B^{i,p}(\boldsymbol{\xi}_g^i) \right] w_g A^p + n_{AB}^{i,p} \boldsymbol{D}_p \boldsymbol{J}_p^{\mathrm{T}}.
\tag{40}
$$

Similar to  $\Delta n_{AB}^i$ , the linearized gap (26) can also be assembled over pallets

$$
\Delta \mathbf{g}_{A} = \sum_{k,l}^{n_{s}^{1}, n_{s}^{2}} \sum_{p=1}^{n_{p}} \Delta \mathbf{g}_{A(k,l)}^{p}. \tag{41}
$$

By exploiting local node numbering and dropping the (k, l) subscripts again, reference to (26), (39), (40) and (41) implies

$$
\Delta \mathbf{g}_{A}^{p} = [\mathbf{N}_{p} + \mathbf{N}_{p}^{\prime}] \Delta \mathbf{\Phi}_{kl}, \tag{42}
$$

where  $3 \times 24$  matrices in (42) are given

$$
N_{p} = \left[ n_{A1}^{1,p} \mathbf{I}, \dots, n_{A4}^{1,p} \mathbf{I}, n_{A1}^{2,p} \mathbf{I}, \dots, n_{A4}^{2,p} \mathbf{I} \right], \quad N_{p}' = \sum_{D=1}^{4} \left( \mathbf{x}_{D}^{1} \otimes \mathbf{P}_{AD}^{1,p} - \mathbf{x}_{D}^{2} \otimes \mathbf{P}_{AD}^{2,p} \right).
\tag{43}
$$

Finally, (39) and (42) are assembled as per (27) and (41) respectively and substituted into (25) along with (A.7) to provide the matrix form for  $\Delta f_{AB}^i$ .

# 5. Examples

The example problems were chosen to demonstrate the robustness and accuracy of the proposed approach. In particular, the proposed method effectively addresses issues 1–3 in Section 1. The first example,

in particular, demonstrates the locking behavior (over-constraint) of the two pass node-on-segment contact method and highlights the effectiveness of the proposed segment-to-segment mortar approach for this problem. Example 2 and 3 shows that in large sliding, non-smooth contact surfaces are smoothed out by the proposed method. Example 2 and 4 also demonstrate how the discrete constraints of node-on-segment cause problems when nodes slide off the boundaries of surfaces. Examples 4, 5 and 6 demonstrate the accuracy of the proposed approach. The remaining examples also demonstrate how robust the mortar segment-to-segment approach is.

In the examples, the segment-to-segment approach is compared to the standard node-on-segment approach [[1]](#ref-1) and the smoothed node-on-segment approach [[7]](#ref-7) and the augmented Lagrange technique was used in all cases for enforcing the constraints. The energy of the residual norm and the maximum contact gap (kgAk1) was used to determine convergence. The gap definition for the mortar method (6) is actually a volume term so to make a valid comparisons, the nodal gap distance used by node-on-segment was normalized by nodal ''tributary'' area. The robustness of the proposed method allowed us to apply a very tight convergence tolerance. The smoothing allowed tight residual energy tolerances but not very tight tolerance on the gap constraint due to locking. The standard node-on-segment method typically locks more severely than the smoothed approach and experiences jumps in forces for large sliding. The following tolerances were used in the example problems $^{4}$ for the different methods.

| Method                                        | Energy tolerance                                             | Gap tolerance                                |
|-----------------------------------------------|--------------------------------------------------------------|----------------------------------------------|
| Node-on-segment<br>Node-on-segment (smoothed) | 103–1<br>105<br>1<br>·<br>·<br>1010–1<br>1020<br>1<br>·<br>· | 102–1<br>105<br>1<br>·<br>·<br>105<br>1<br>· |
| Mortar                                        | 1020<br>1<br>·                                               | 1010<br>1<br>·                               |

The two pass symmetric version of node-on-segment was used in the examples. For the node-on-segment without smoothing, we varied tolerances to get the problems to run as far as possible. Furthermore, when noted, a segment ''freezing'' trick was used to get node-on-segment to converge when slave nodes ''chatter'' near master node edges and vertices. This freezing forces the slave node to pick one master facet during the iterations when chatter is detected.

All results are shown for both cases of non-mortar side specification. The legends in all plots denote the designated non-mortar side in parentheses. Clearly, it is seen that the non-mortar side designation will cause some bias. Neverthess, as expected, it appears the bias is not serious when the two sides of the mesh are sufficiently refined.

Example problems 3 and 4 use small deformation kinematics for the elements for benchmark purposes. Nevertheless, large deformation kinematics are used for the contact algorithm. The remaining problems are all large deformation kinematics and use the neo-Hookean, hyperelastic material [[18, Eq. (9.2.3)]](#ref-18). Here, we specify the Youngs modulus E and Poissons ratio m in the example problems in lieu of the shear modulus l and bulk modulus K used in [[18]](#ref-18).

## 5.1. Example 1: Beam bending

This example demonstrates the locking free behavior of the proposed method. Two 10 · 1 beams (E ¼ 1; m ¼ 0) (Fig. 4) are sandwiched together by an ambient pressure p ¼ 0:1. The beam is then bent by applying a moment to the end of the beam. Fig. 4(b) shows the resulting beams when the beams are merged

$^{4}$ Except for Example 4 where different tolerances were used for patch test comparisons.

![](_page_13_Picture_2.jpeg)

Fig. 4. Sandwiched beams in bending. (a) Beam is subjected to ambient pressure over entire outer surface. Moment is then applied at the end. (b) Results for a mesh where a single mesh with no contact surface is considered. (c) Results illustrating the locking with the dissimilar mesh using node-on-segment contact. (d) Results from analysis with the non-mortar surface on the fine (upper) surface and (e) non-mortar surface on the coarse (lower) surface.

(no sliding) such that the deformations are conforming across the interface. Fig. 4(c)–(e) show the results where a sliding surface is placed between two dissimilarly meshed beams. The two pass node-on-segment demonstrates locking in Fig. 4(c) since the applied pressure is sufficiently high to force all contact constraints to be active along the interface. Consequently, the interface cannot bend and the beams lock. Their is no locking for the mortar results in (d) and (e). The gap constraint in this segment-to-segment mortar approach essentially forces the weighted average volume to be zero across the interface. Consequently, nodes can actually ''penetrate'' the opposing surface as illustrated in the detail of 4(e). This allows the interface to bend despite having all constraints active. Fig. 5 shows displacement versus moment for the beams in (b)–(e). Because little sliding occurs due to symmetry, the merged conforming beam can be compared with the beam with sliding. The conforming results compare well with the beams simulated using the proposed method. The node-on-segment analysis diverged after the moment reached 0.03.

## 5.2. Example 2: Ironing

In this problem, depicted in Fig. 6, a cylindrical die ðE ¼ 1000; m ¼ 0:3Þ is pressed into the slab ðE ¼ 1; m ¼ 0:3Þ and then slid over the surface. The die, with a center initially located 2.5 units from the left edge of the slab, travels )1.4 units in the vertical direction from time 0–0.2 s and then 4 units in the horizontal direction in the remaining 1.3 s. The slab dimensions are 9 · 4 · 3 and the die is 0.2 thick, 5.2 wide with a radius of 3. In the simulation, a regular coarse (Fig. 6), regular fine (Fig. 7(a)) and irregular (Fig. 7(b)) mesh were used and some of the results are shown in Fig. 8. Standard node-on-segment could not achieve convergence, to any degree, on any of the meshes used in this example, so that smooth node-on-

![](_page_14_Figure_2.jpeg)

Fig. 5. Displacement versus moment from beam bending example. Here, the non-mortar side is chosen on the fine (upper) surface and coarse (lower) surface and both results compare well with the conforming results.

![](_page_14_Picture_4.jpeg)

Fig. 6. Results for four time steps on ironing example problem. The die is fully lowered at time t = 0.2 and then slid across the slab over the remaining time.

segment was used instead for comparison purposes. The smoothed node-on-segment applied to the fine mesh actually diverged at time  $\approx 1.3$ . The analysis could easily be run to completion with a gap tolerance of  $1\times 10^{-3}$  suggesting that locking was the problem. In fact, the gap tolerance of  $1\times 10^{-5}$  appeared to be as tight a tolerance as possible on most of the example problems for the smoothed node-on-segment. Smooth node-on-segment did run to completion on the coarser mesh with a gap tolerance of  $1\times 10^{-5}$ . Fig. 9 shows detailed results for the different cases. Comparison of coarse and fine mesh results show some convergence

![](_page_15_Picture_2.jpeg)

Fig. 7. Fine regular (a) and irregular mesh (b) used in cylinder ironing example. (c) Mesh used for sliding block problem.

![](_page_15_Figure_4.jpeg)

Fig. 8. Applied forces versus time for three analyses: segment-to-segment on coarse regular mesh with indenter as non-mortar surface, node-on-segment on fine regular mesh and segment-to-segment on irregular mesh with indenter as non-mortar surface.

toward a single curve in Fig. 9. When the Poissons ratio is increased to m ¼ 0:499 the slab expands transversely such that it slides off the outside edges of the indenter as seen in Fig. 10(a). Because nodes sliding off the boundary causes jumps in the contact forces, convergence could not be achieved for the nodeon-segment approaches. Fig. 11 shows that forces are smooth with the segment-to-segment mortar approach. Finally, a 1 · 1 block was slid across the slab as seen in Figs. 7(c) and 10(b). This problem is

![](_page_16_Figure_2.jpeg)

Fig. 9. Applied force from time 0.2 to 0.85 from simulations using mortar segment-to-segment method and smooth node-on-segment methods. The mortar method was applied to coarse and fine regular mesh with both stiff indenter and flexible slab as the non-mortar surface. The node on segment was also applied to fine and coarse mesh.

![](_page_16_Picture_4.jpeg)

Fig. 10. Mesh at time 0.8 for nearly incompressible cylinder problem and block problem.

particularly difficult since the outside corners experience nearly singular stresses. In this analysis, convergence could only be achieved for the case where the non-mortar side was applied to the block since the slab mesh was too coarse. Convergence could not be achieved using smooth or non-smooth node-on-segment methods to any extent. Simulation where the block was the slave side in a single pass node-on-segment analysis still had no success. The resulting force for the block simulation is shown in Fig. 11 and is seen to be relatively smooth considering the coarse mesh.

## 5.3. Example 3: Rotating spheres

Concentric spheres (E = 1, v = 0.3) are pressurized internally with p = 0.1 and rotated relative to each other as shown in Figs. 12 and 14. As mentioned, the proposed method tends to smooth out the surfaces as compared to the standard node-on-segment approach as seen in Fig. 13. The detail in Fig. 12(b) again shows how the mortar segment-to-segment approach allows nodes to apparently "penetrate" the opposing

![](_page_17_Figure_2.jpeg)

Fig. 11. Applied force versus time from mortar segment-to-segment simulation of cylinder problem where the flexible slab and stiff indenter are non-mortar surface and block problem where the block mesh is the non-mortar side.

![](_page_17_Picture_4.jpeg)

Fig. 12. (a) Concentric spheres with initially conforming mesh. (b) Results where the upper surface was used as the non-mortar surface. (c) Results from node-on-segment.

surface. The non-smooth node-on-segment forces nodes to remain on the surface (Fig. 12(c) detail) causing very high pressure whereas the pressure for the mortar segment-to-segment approach and smooth node-onsegment approaches remain accurate as seen in Fig. 13.

For the dissimilar meshes in Fig. 14, the problem is somewhat more difficult. The constraints are not satisfied in the initial mesh for any of the methods. It is easy to move the nodes using the mortar segmentto-segment approach for g$^{A}$ ¼ 0everywhere although this is a non-linear problem (Fig. 14). Due to overconstraint, it really is not feasible to solve this (relocation) problem for the two pass node-on-segment approaches, although the smoothed method comes very close. The pressure versus rotation in Fig. 15 shows the node-on-segment approach diverging. The mortar segment-to-segment with the non-mortar surface on the coarse (outer) sphere shows very good results but some increase in pressure is seen with the non-mortar

![](_page_18_Figure_2.jpeg)

Fig. 13. Maximum pressure versus rotation for different approaches based on meshes in Fig. 12.

![](_page_18_Figure_4.jpeg)

Fig. 14. (a) Concentric spheres with initially dissimilar mesh. (b) Mesh after nodal relocation with non-mortar surface on coarse mesh. (c) Results after rotation with non-mortar surface on coarse mesh.

surface on the fine (inner) sphere. For the latter, the error is due to the fact that the finer Lagrange interpolation resolves more of the details of the coarse mesh.

## 5.4. Example 4: Patch test and sliding

This example demonstrates contact patch test results and how the segment-to-segment approach behaves smoothly as the contact surface boundaries are evolving. Fig. 16(a)–(c) show the mesh ðE ¼ 1; m ¼ 0:3Þ used for the contact patch test. A uniaxial compression is simulated by applying a vertical z displacement to the top of the mesh in 16(c). The gap convergence tolerance was tightened to 5.0 · 10$^{15}$ for this problem for

![](_page_19_Figure_2.jpeg)

Fig. 15. Maximum pressure versus rotation for different approaches based on meshes in Fig. 14.

better accuracy. By normalizing the exact z stress to one, the maximum normalized stress errors for the different integration rules $^{5}$ using the mortar segment-to-segment and two pass node-on-segment is shown below.

| Method | 13  | 7   | 4   | 1   | Node-on-segment |
|--------|-----|-----|-----|-----|-----------------|
| Error  | 108 | 106 | 105 | 103 | 103             |
|        | 1.8 | 3.7 | 3.7 | 3.2 | 3.5             |
|        | ·   | ·   | ·   | ·   | ·               |

In the event the interface mesh is not warped as in Fig. 16, i.e. elements faces are square, all the above methods exactly satisfy the patch test. $^{6}$ The node-on-segment results do not satisfy the contact patch test when elements are warped as seen in the above table. In fact, the table shows, one point integration yields about the same error in the patch test (Fig. 16) yet it does not lock like the node-on-segment approach. One point integration was relatively efficient and could be a viable approach for an explicit time integration finite element code.

Next, the upper block is rotated (Fig. 16(d)) and the interface force varies as the interface area varies as seen in Fig. 17. The results from the mortar segment-to-segment approach seen in Fig. 17 hardly vary for the different integration rules and are quite smooth although a relatively small bias between the upper (coarse) and lower (fine) mesh is noticed. On the other hand, the node-on-segment results are not smooth. In fact, despite efforts to modify convergence tolerances and time step size to get convergence, the node-onsegment method could not go beyond 35 since the nodal forces change too drastically as slave nodes ''slide off'' the boundary of the contact surface. It is noted that the energy residual tolerance needed to be increased to 1 · 10$^{18}$ at the point that the blocks reached 90 rotation to complete the mortar segment-tosegment simulations. This was the only time the convergence tolerance was modified for any of the example problem mortar simulations.

$^{5}$ Number of integration points per pallet.

$^{6}$ Symmetry provides exact patch test results with even 1 point integration despite bilinear terms in the integrand of $\int_{\gamma} N_A^1 d\gamma$.

![](_page_20_Picture_2.jpeg)

Fig. 16. Axially loaded blocks. (a) Upper surface mesh, (b) lower surface mesh and (c) undeformed 3D block mesh. (d) Blocks after vertical applied displacement and 45 rotation.

![](_page_20_Figure_4.jpeg)

Fig. 17. Axial force versus rotation of upper block. Plot shows mortar results for different integration rules. The node-on-segment analysis diverged at 35 rotation due to its apparent non-smoothness.

## 5.5. Example 5: Pressurized thick spheres

This example illustrates the discrete error convergence behavior for a 3D mesh with a curved dissimilar interface. An internally pressurized sphere with inner radius 1.0and outer radius 1.4 ðE ¼ 1; m ¼ 0:3Þ was modeled by a single octant exploiting symmetry. Fig. 18 shows the three meshes evaluated and the energy norm of the error is plotted verses mesh size ''h'' in Fig. 19 for the linear elasticity problem (large deformation kinematics were still used for the contact surface). Fig. 19 also shows the error for a thick sphere

![](_page_21_Picture_2.jpeg)

Fig. 18. Three meshes used in pressurized thick sphere analysis.

![](_page_21_Figure_4.jpeg)

Fig. 19. Energy norm of the error for mortar segment-to-segment approach and conforming node-on-node mesh.

using the a conforming mesh and demonstrates optimal order of convergence for the mortar segment-to-segment approach.

## 5.6. Example 6: Hertzian contact

The initial and displaced shapes are shown in Fig. 20 for the Hertz cylindrical contact problem  $(E=1, \nu=0.2)$ . A pressure is applied to the upper cylinder and the bottom node on the symmetry plane is held fixed. Again, small deformation kinematics is used for the elements and large deformation kinematics is used for the segment-to-segment contact surface. The resultant contact pressure is shown from cases where the non-mortar surface is coincident with the coarse (upper) and fine (lower) meshes in Figs. 21 and 22 respectively.

## 5.7. Example 7: Pressed concentric spheres

In this example, the octant of concentric spheres from Example 5 is impacted by a rigid wall at the top and and pressed against the bottom rigid surface as shown in Fig. 23. The resulting interface force versus time is shown in Fig. 24. Whereas the segment-to-segment approach can force the spheres to lay down on

![](_page_22_Picture_2.jpeg)

Fig. 20. Hertz cylinder example.

![](_page_22_Figure_4.jpeg)

Fig. 21. Contact pressure distribution from analysis with non-mortar surface on coarse (upper) mesh.

the bottom rigid surface, the node-on-segment approach fails. Its not clear if this failure is from the nonsmooth surfaces or locking, although there is not much sliding. Mortar results see little bias as to which side is used as the non-mortar surface.

## 5.8. Example 8: Spheres in sphere

In this example, a solid sphere ðR ¼ 0:6; E ¼ 1:0; m ¼ 0:3Þ is placed within a hollow sphere ðR$^{0}$ ¼ 2:0; Ri ¼ 0:7; E ¼ 1:0; m ¼ 0Þ and a uniform body force is applied to the solid sphere such that it is pressed into the outer hollow sphere (Fig. 25). Fig. 25 shows the resulting deformation from simulation where the non-mortar surface was on the finely meshed (outer) cylinder. The node-on-segment method

![](_page_23_Figure_2.jpeg)

Fig. 22. Contact pressure distribution from analysis with non-mortar surface on fine (lower) mesh.

![](_page_23_Picture_4.jpeg)

Fig. 23. Rigid wall impacting concentric spheres. (a) After pressurization, (b) time 15, (c) time 20and (d) time 26.5.

failed at time 2.7 where little deformation has occurred as seen from Fig. 25(b). In fact, the segment ''freezing'' was necessary to get convergence at any time step for node-on-segment due to chatter. With the non-mortar side on the coarse (inner) sphere, the analysis failed at time 17.9 but still experienced a large amount of deformation. A finer mesh for the solid sphere is probably necessary here. Fig. 26 shows the displacement of the center of the sphere versus time for the different approaches.

# 6. Conclusion

In this work, a 3D large deformation implementation of a segment-to-segment contact approach was developed and demonstrated on a variety of difficult contact problems. The mortar approach was adopted

![](_page_24_Figure_2.jpeg)

Fig. 24. Force versus time for concentric spheres impacted by rigid wall.

![](_page_24_Figure_4.jpeg)

Fig. 25. Trajectory of solid sphere pressed against hollow sphere from analysis with fine (outer) mesh as non-mortar surface: (a) time 0, (b) time 2.7, (c) time 17.9 and (d) time 31.3.

![](_page_25_Figure_2.jpeg)

Fig. 26. Center nodal vertical displacement versus time for solid sphere pressed into hollow sphere.

for the Lagrange multiplier interpolation such that a designated mortar and non-mortar surface was used in the implementation. The proposed method excluded certain terms in the calculation of the contact force to ease the implementation but sacrificed symmetry in the process. The numerical integration technique used to evaluate the contact surface integrals and the process to linearize the resulting contact forces was presented. Particular attention was given to momentum conservation in the implementation. It is shown that linear momentum conservation places certain requirements on the integration scheme and that the proposed scheme satisfies it by construction. The necessity to choose a mortar and non-mortar side is restrictive but eliminates the locking encountered by the two pass node-on-segment approach. The proposed method can exactly satisfy patch tests for surfaces composed of triangle segments and affine quadrilateral segments from tetrahedral and trilinear hexahedral meshes respectively. The order of integration affects the results of the patch test for interfaces composed of arbitrary segments formed from hexahedral elements. Furthermore, homogenous stress fields cannot be transmitted across curved interfaces in general. Nevertheless, optimal convergence was demonstrated for a small deformation problem with a curved contact surface in Example 5. A number of example problems demonstrated the superior robustness of the proposed approach over classical node-on-segment and smooth node-on-segment. This robustness is attributed to the follow facts:

- 1. The method does not lock.
- 2. Contact forces vary smoothly during large sliding.
- 3. Contact forces do not jump as nodes slide off the contact boundary.

Further work includes the incorporation of friction into the formulation and, possibly, a symmetric implementation.

# Appendix A. Average nodal normal calculation

In this section, the method used for computing and linearizing the vertex normal is described. Consider a vertex A on the non-mortar surface with  $n_A$  segments attached (Fig. 1). At time t, the vertex normal is computed by averaging normals from surrounding segments using the formula

$$
\mathbf{v}_{A}(t) = 1 / \left\| \sum_{i=1}^{n_{A}} \mathbf{n}_{j}(t) \right\| \sum_{i=1}^{n_{A}} \mathbf{n}_{j}(t), \tag{A.1}
$$

where  $n_i$  is the normal computed at the corner of each facet j from edge vectors  $\mathbf{v}_i$  common to node A i.e.

$$
\mathbf{n}_{i}(t) = \mathbf{v}_{i}(t) \times \mathbf{v}_{i+1}(t) / \|\mathbf{v}_{i}(t) \times \mathbf{v}_{i+1}(t)\|. \tag{A.2}
$$

Edge vectors are computed from the current nodal positions, for example  $\mathbf{v}_j(t) = \mathbf{x}_B^1 - \mathbf{x}_A^1$  referring to Fig. 1. With (A.2) in (A.1), the linearization of the vertex normal becomes unnecessarily complicated. A simplified version is used where the normal  $\mathbf{n}_j'$  at time t is defined:

$$
\mathbf{n}_{i}'(t) = \mathbf{v}_{i}(t) \times \mathbf{v}_{i+1}(t) / \|\mathbf{v}_{i}(0) \times \mathbf{v}_{i+1}(0)\|, \tag{A.3}
$$

where  $\mathbf{v}_j(0)$  refers the edge vector computed from reference positions i.e.  $\mathbf{v}_j(0) = \mathbf{X}_B^1 - \mathbf{X}_A^2$ . The following definition for the average normal is then used in our implementation

$$
\mathbf{v}_{A}(t) = 1 / \left\| \sum_{j=1}^{n_{A}} \mathbf{n}'_{j}(0) \right\| \sum_{j=1}^{n_{A}} \mathbf{n}'_{j}(t). \tag{A.4}
$$

Although  $\|\mathbf{v}_A(t)\| \neq 1$  after t = 0, this would not have any adverse effects in the analysis since the magnitude  $1/\|\mathbf{v}_A(t)\|$  can be considered embedded in the pressure  $p_A$ . Hence,  $p_A$  can be considered a nominal stress and the true stress is recovered via  $p_A^{\text{true}} = \|\mathbf{v}_A(t)\|p_A$ . The linearization of (A.4) is then computed from

$$
\Delta \mathbf{v}_{A}(t) = 1 / \left\| \sum_{j=1}^{n_{A}} \mathbf{n}'_{j}(0) \right\| \sum_{j=1}^{n_{A}} \Delta \mathbf{n}'_{j}(t), \\
\Delta \mathbf{n}'_{j}(t) = \left[ \Delta \mathbf{v}_{j}(t) \times \mathbf{v}_{j+1}(t) + \mathbf{v}_{j}(t) \times \Delta \mathbf{v}_{j+1}(t) \right] / \|\mathbf{v}_{j}(0) \times \mathbf{v}_{j+1}(0)\|. \tag{A.5}
$$

By exploiting the identities

$$
\boldsymbol{\omega} \times \boldsymbol{x} = \widehat{\mathbf{W}} \boldsymbol{x} \quad \text{where} \quad \widehat{\mathbf{W}} = \begin{bmatrix} 0 & -\omega_3 & -\omega_2 \\ \omega_3 & 0 & -\omega_1 \\ \omega_2 & \omega_1 & 0 \end{bmatrix}
\tag{A.6}
$$

and  $\Delta \mathbf{v}_j = \Delta \mathbf{x}_B^1 - \Delta \mathbf{x}_A^1$  along with some algebra, Eq. (A.5) can be rewritten in matrix form

$$
\Delta \mathbf{v}_A = \widehat{\mathbf{W}}_A \Delta \mathbf{\Phi}_A,\tag{A.7}
$$

where the matrix  $\widehat{\boldsymbol{W}}_A \in \mathbb{R}_{3\times 3*n_A}$  is formulated in terms of edges  $\mathbf{v}_j$  attached to the vertex A and  $\Phi_A \in \mathbb{R}_{3*n_A}$  is the vector of the coordinates  $\mathbf{x}^1$  of the nodes forming the edges common to vertex A.

# Appendix B. Compute $E^i$ and $D_p$ for Eq. (33)

As described in Section 3.1, the non-mortar facet k is used to form a plane for determining the overlap of opposing mortar facets l. Exploiting local node numbering for the facets k and l, the plane is formed from the geometric center  $x_0$  (i.e.  $\xi^1 = 0$ ) and center normal n of facet k

$$
x_0 = \sum_{A=1}^{4} N_A^1(\mathbf{0}) x_A^1, \quad \mathbf{n} = x_{,\xi}^1(\mathbf{0}) \times x_{,\eta}^2(\mathbf{0}) / \|x_{,\xi}^1(\mathbf{0}) \times x_{,\eta}^2(\mathbf{0})\|,
\tag{B.1}
$$

where the surface tangents are computed

$$
\boldsymbol{x}_{,\xi}^{1} = \sum_{A=1}^{4} N_{,\xi_{A}}^{1}(\mathbf{0}) \boldsymbol{x}_{A}^{1} \quad \boldsymbol{x}_{,\eta}^{1} = \sum_{A=1}^{4} N_{,\eta_{A}}^{1}(\mathbf{0}) \boldsymbol{x}_{A}^{1}. \tag{B.2}
$$

Both non-mortar and mortar segment nodes are then projected onto the plane via

$$
\tilde{\mathbf{x}}_{A}^{i} = \mathbf{x}_{A}^{i} - [(\mathbf{x}_{A}^{i} - \mathbf{x}_{0}) \cdot \mathbf{n}]\mathbf{n}. \tag{B.3}
$$

Linearizing (B.3) is straightforward such that

$$
\Delta \tilde{\mathbf{x}}_{A}^{i} = [\mathbf{I} - \mathbf{n} \otimes \mathbf{n}] \Delta \mathbf{x}_{A}^{i} + \mathbf{n} \otimes \mathbf{n} \Delta \mathbf{x}_{0} - \mathbf{n} \otimes (\mathbf{x}_{A}^{i} - \mathbf{x}_{0}) \Delta \mathbf{n} = \mathbf{E}_{A}^{i} \Delta \mathbf{\Phi}_{kl}
\tag{B.4}
$$

and  $E_A^i$  is a 3×24 matrix computed accordingly from the definition of  $\Delta \Phi_{kl}$  in (33<sub>3</sub>) and linearization of (B.1) and (B.2). The 12×24 matrix  $E^i$  is then assembled from the matrices  $E_A^i$  as

$$
\boldsymbol{E}^{i} = \left\{ \begin{array}{c} \boldsymbol{E}_{1}^{i} \\ \vdots \\ \boldsymbol{E}_{4}^{i} \end{array} \right\}. \tag{B.5}
$$

The definition for the matrix  $D_p$  in (33) and  $x_c$  can be written according to Fig. 27

$$
\left\{ \begin{array}{l} \Delta x_p \\ \Delta x_{p+1} \\ \Delta x_c \end{array} \right\} = \mathbf{D}_p \Delta \mathbf{\Phi}_{kl}, \qquad \mathbf{x}_c = \frac{1}{n_p} \sum_{p=1}^{n_p} \mathbf{x}_p. \tag{B.6}
$$

The computation of  $x_p$  and  $x_{p+1}$  depends on how the vertex was formed. From Fig. 27(b) it is seen that  $x_{p+1} = \tilde{x}_{A+1}^1$  such that rows in  $E^1$  are used in the linearization

$$
\Delta \mathbf{x}_{p+1} = \mathbf{E}_{A+1}^1 \Delta \mathbf{\Phi}_{kl} \tag{B.7}
$$

as prescribed by (B.4). Thus, to assemble the  $9 \times 24$  matrix  $D_p$  the second three rows will coincide with the  $3 \times 24$  matrix  $E_{A+1}^1$  i.e.

$$
\mathbf{D}_{p}^{\mathrm{T}} = [\mathbf{d}_{1}^{p}, \mathbf{d}_{2}^{p}, \mathbf{d}_{3}^{p}] \text{ where } \mathbf{d}_{2}^{p} = \mathbf{E}_{A+1}^{1^{\mathrm{T}}}.
\tag{B.8}
$$

The situation is more complicated for the point  $x_p$  in Fig. 27 where  $x_p = x_{int}$ . The Cyrus-Beck parametric line clipping algorithm described in [[16]](#ref-16) and recast here is used to find  $x_{int}$  from Fig. 27 such that

![](_page_27_Figure_16.jpeg)

Fig. 27. (a) Pallet p is formed by  $x_p$ ,  $x_{p+1}$  and  $x_c$  (b) Points on pallet correspond to projected segments  $\tilde{k}$  and  $\tilde{l}$  such that  $x_p = x_{\text{int}}$  and  $x_{p+1} = \tilde{x}_{d+1}^1$ . (c) Pathological edge-on-edge case.

$$
\mathbf{x}_{\text{int}} = \tilde{\mathbf{x}}_{A}^{1} - \frac{\left(\tilde{\mathbf{x}}_{B}^{2} - \tilde{\mathbf{x}}_{A}^{1}\right) \times \left(\tilde{\mathbf{x}}_{B+1}^{2} - \tilde{\mathbf{x}}_{B}^{2}\right) \cdot \mathbf{n}}{\left(\tilde{\mathbf{x}}_{A+1}^{1} - \tilde{\mathbf{x}}_{A}^{1}\right) \times \left(\tilde{\mathbf{x}}_{B+1}^{2} - \tilde{\mathbf{x}}_{B}^{2}\right) \cdot \mathbf{n}} \left(\tilde{\mathbf{x}}_{A+1}^{1} - \tilde{\mathbf{x}}_{A}^{1}\right), \tag{B.9}
$$

where n is the normal for plane p as in Fig. 3. Linearizing (B.9) is laborious, yet straightforward, with the result used for assembling the first three rows in  $D_p$  i.e.

$$
\Delta \mathbf{x}_{\text{int}} = \mathbf{E}_{\text{int}} \Delta \mathbf{\Phi}_{kl} \quad \text{such that} \quad \mathbf{d}_1^p = \mathbf{E}_{\text{int}}^T \tag{B.10}
$$

and  $E_{\rm int}$  schematically represents the linearization of (B.9). Finally, from (B.6)<sub>2</sub>

$$
d_3^p = \frac{1}{n_p} \sum_{p=1}^{n_p} d_1^p. \tag{B.11}
$$

When the non-mortar and mortar facet edges overlap (Fig. 27(c)), the denominator in (B.9) is zero and  $x_{\text{int}}$  is undefined. In this case, the pallet vertex is a segment vertex such then  $x_p = x_B^2$  and  $x_{p+1} = x_{A+1}^1$  as illustrated in Fig. 27(c). The linearization is then handled as in (B.7) i.e.  $\Delta x_p = E_B^2 \Delta \Phi_{kl}$ .

# References

- <a id="ref-1"></a>[1] J.O. Hallquist, G.L. Goudreau, D.J. Benson, Sliding interfaces with contact-impact in large-scale Lagrangian computations, Comput. Methods Appl. Mech. Engrg. 51 (1985) 107–137.
- <a id="ref-2"></a>[2] P. Papadopoulos, R.L. Taylor, A mixed formulation for the finite element solution of contact problems. Technical Report UCB/ SEMM Report 90/18, University of California at Berkeley, 1990.
- <a id="ref-3"></a>[3] F. Brezzi, M. Fortin, Mixed and Hybrid Finite Element Methods, Springer Verlag, New York, 1991.
- <a id="ref-4"></a>[4] Engelmann B. Nike2d: User manual. Technical Report UCRL-MA-105413, Lawrence Livermore National Laboratory, University of California, 1991.
- <a id="ref-5"></a>[5] V. Padmanabhan, T.A. Laursen, Surface smoothing procedure for large deformation contact analysis, Finite Elem. Anal. Des. 37 (2001) 173–198.
- <a id="ref-6"></a>[6] P. Wriggers, L. Krstulovic-Opara, On smooth finite element discretization for frictional contact problems, Z. Angew. Math. Mech. 80 (2000) 77–80.
- <a id="ref-7"></a>[7] M.A. Puso, T.A. Laursen, A 3D contact smoothing algorithm using gregory patches, Int. J. Numer. Methods Engrg. 54 (2002) 1161–1194.
- <a id="ref-8"></a>[8] W.J.T. Daniel, T. Belytschko, G. Ventura, A monolithic smoothing-gap algorithm for contact-impact based on the signed distance function, Int. J. Numer. Methods Engrg. 55 (2002) 101–125.
- <a id="ref-9"></a>[9] G. Zavarise, P. Wriggers, A segment-to-segment contact strategy, Math. Comput. Modell. 28 (1998) 497-515.
- <a id="ref-10"></a>[10] J.C. Simo, P. Wriggers, R.L. Taylor, A perturbed Lagrangian formulation for the finite element solution of contact problems, Comput. Methods Appl. Mech. Engrg. 50 (1985) 163–180.
- <a id="ref-11"></a>[11] P. Papadopoulos, R.L. Taylor, A mixed formulation for the finite element solution of contact problems, Comput. Methods Appl. Mech. Engrg. 50 (1992) 163–180.
- <a id="ref-12"></a>[12] C. Bernardi, Y. Maday, A.T. Patera, A new nonconforming approach to domain decomposition: The mortar element method, in: H. Brezia, J.L. Lions (Eds.), Nonlinear Partial Differential Equations and their Applications, Pitman and Wiley, 1992, pp. 13–51.
- <a id="ref-13"></a>[13] F.B. Belgacem, P. Hild, P. Laborde, Approximation of the unilateral contact problem by the mortar finite element method, C. R. Acad. Sci. 324 (1997) 123–127.
- <a id="ref-14"></a>[14] P. Hild, Numerical implementation of two nonconforming finite element methods for unilateral contact, Comput. Methods Appl. Mech. Engrg. 184 (2000) 99–123.
- <a id="ref-15"></a>[15] T.W. McDevitt, T.A. Laursen, A mortar-finite element formulation for frictional contact problems, Int. J. Numer. Methods Engrg. 48 (2000) 1525–1547.
- <a id="ref-16"></a>[16] J. Foley et al., Computer Graphics, Principles and Practice, second ed., Addison-Wesley, Reading, 1997.
- <a id="ref-17"></a>[17] G.R. Cowper, Gaussian quadrature formulas for triangles, Int. J. Numer. Methods Engrg. 7 (1973) 405-408.
- <a id="ref-18"></a>[18] J.C. Simo, T.J.R. Hughes, Computational Inelasticity, Springer-Verlag, New York, 1997.
