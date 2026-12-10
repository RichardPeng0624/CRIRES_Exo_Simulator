<img width="360" height="360" alt="EXOCRIRES_logo_white_centered" src="https://github.com/user-attachments/assets/a98d80a6-b776-4c6b-bb42-a7a1b3aa3cd3" />

# EXOCRIRES
-- An end-to-end CRIRES+ observation simulator for direct-imaged planets-- 

Welcome to EXOCRIRES V1.0! This is a 2-D synthetic observation pipeline/mock observation generator to analyze the feasibility of high-contrast spectroscopy for direct-imaged planetary systems.

The current version is: V1.16.5, updated on 10/Dec/2026:
1. **Planet-column normalisation in the likelihood** (`spectra_processor`, `fast_likelihood_calculator`).
   - New option `normalize_planet_column=True` scales the planet model to unit noise-weighted norm in each order, row and velocity.
   - This removes an offset of about −9.5 ln L per order that comes only from the template's arbitrary flux unit.
   - The fit and the peak-relative significance are unchanged. The default (`False`) reproduces earlier results.
2. **PSF-core fix for L and M bands** (`psf_core_fix.py`).
   - The ETC underestimates the flux in its narrowest extraction apertures (1 and 3 pixels). In L and M this leaves the reconstructed PSF with a dip at its center.
   - The fix models the PSF at each order and detector with a long-exposure optical transfer function (OTF). It then redistributes the flux of the central 5 pixels to match the modelled PSF shape.
   - The 5-pixel total, the outer pixels and the total flux are kept from the ETC.
   - Apply it with `fix_psf_core(...)`, or `psf_core_fix=True` in the 2D notebook. K2166 is left unchanged.

The overall workflow is here:

<img width="1920" height="1080" alt="flow_chart_poster" src="https://github.com/user-attachments/assets/9ec21fe6-6d23-43d5-acc9-13dfbff1037e" />


