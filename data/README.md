# Data (not included)

Place the public files here before running `notebooks/analysis_log.ipynb`.

## PISA 2022 → `data/pisa2022/`
From the OECD PISA 2022 database (SPSS format):
- `CY08MSP_STU_QQQ.SAV` (student questionnaire: ANXMAT, MATHEFF, ESCS, ST004D01T, W_FSTUWT, PV1MATH–PV10MATH)
- `CY08MSP_STU_COG.SAV` (scored cognitive items, item timing `…TT`, time to first action `…F`, number of actions `…A`)

The notebook converts them to `cog_math.parquet`, `qqq.parquet` and `analysis_frame.parquet` in the same folder.

## PISA 2012 → `data/pisa2012/`
- `student2012.rda` and `scoredItem2012.rda` from the R package PISA2012lite (Biecek, 2014; https://github.com/pbiecek/PISA2012lite), a conversion of the official OECD files that we checked against the official codebooks.

## Released items (optional) → `data/released/`
- `pisa2022_released_de.pdf`: released PISA 2022 mathematics items, used only to count how many analysed items are public.
