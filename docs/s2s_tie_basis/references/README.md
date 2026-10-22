# Reference retrieval record

Retrieved on 2026-10-22. These references support candidate algorithms; they do not establish the proprietary Abaqus tie implementation.

## Downloaded and checked

- `wohlmuth_2002_comparison_dual_spaces.pdf`: Barbara I. Wohlmuth, *A comparison of dual Lagrange multiplier spaces for Mortar finite element discretizations*, ESAIM: M2AN 36(6) (2002), 995-1012. DOI: https://doi.org/10.1051/m2an:2003002 . Official journal archive download: https://numdam.org/item/M2AN_2002__36_6_995_0.pdf . 18 pages, 658693 bytes. Text inspected on printed pp. 996-1000; printed p. 997 rendered and visually checked in `wohlmuth_2002_p997.png`.
- Printed p. 997: equation (1.3) is the weak jump constraint; (1.4) is the equivalent saddle-point formulation; (1.5) is the interface matrix equation including separate boundary/wirebasket unknowns. The following text defines dual biorthogonality and explains why a diagonal slave matrix gives local elimination. Section 2 supplies dual-space examples; Section 2.2 begins the 3D case on printed p. 1000. This paper studies an elliptic scalar problem, so extending to vector elasticity and finite surface geometry requires additional derivation.

## Confirmed metadata/abstract, full text not retrieved

- Michael A. Puso, *A 3D mortar method for solid mechanics*, IJNME 59(3) (2004), 315-336. https://doi.org/10.1002/nme.865 . Publisher abstract explicitly mentions dual-space interpolation and degree-of-freedom reduction, and initialization-only projection integration. **No equation-level verification of this paper has been completed.** Official PDF request returned HTTP 403.
- Barbara I. Wohlmuth, *A Mortar Finite Element Method Using Dual Spaces for the Lagrange Multiplier*, SIAM J. Numer. Anal. 38(3) (2000), 989-1012. https://doi.org/10.1137/S0036142999350929 . Official PDF link redirected to an access-controlled abstract page. The downloaded 2002 paper above is an accessible follow-up, not the same paper.
- Alexander Popp, *Mortar Methods for Computational Contact Mechanics and General Interface Problems*, doctoral thesis (2012). https://mediatum.ub.tum.de/doc/1109994/1109994.pdf . Web access was rate-limited; direct request timed out. Not downloaded or read.

PowerShell and system curl additionally failed TLS initialization with Windows Schannel SEC_E_NO_CREDENTIALS. Successful archive retrieval used project Python urllib with normal certificate verification.
