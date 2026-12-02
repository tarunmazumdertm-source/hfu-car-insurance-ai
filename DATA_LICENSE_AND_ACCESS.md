# CarDD data access and licence checklist

## Official source

- Website: https://cardd-ustc.github.io/
- Licensing form: linked from the official website
- Licence PDF: https://cardd-ustc.github.io/docs/CarDD_license.pdf
- Contact: wangxk0624@mail.ustc.edu.cn
- Paper DOI: https://doi.org/10.1109/TITS.2023.3258480

## Conditions to confirm in writing

The official licence says the data is owned by the PIC Lab at the Chinese Academy of Sciences; research use requires prior consent; commercial use requires prior authorisation; and the dataset cannot be transferred or distributed to third parties without prior authorisation. It requires citation of the CarDD paper in publications.

Before downloading or sharing, get written clarification of:

- Which named researchers/students may access the data.
- Whether a university team shared drive is permitted.
- Whether copies may be stored on personal computers and backed up to cloud storage.
- Whether training in a third-party GPU cloud is permitted.
- Whether derived labels, screenshots, sample images, checkpoints and model weights may be shared.
- Whether use of trained models in Streamlit Community Cloud is permitted.
- Whether public demonstrations or papers may show example images from the dataset.

Do not infer permission for one use from permission for another. Keep the email response with project records. If permission is not granted, stop CarDD processing and use a separate dataset whose licence explicitly permits the intended academic use and sharing.

## Recommended storage design

- Original authorised CarDD: local encrypted SSD, outside GitHub repository.
- Backup: only a storage location expressly approved by the licence response.
- GitHub: code, empty directory markers, synthetic non-sensitive fixtures, metadata templates and documentation only.
- Streamlit Cloud: app source code and user-uploaded demo image; no CarDD dataset bundled.

## Dataset facts from the paper

CarDD contains 4,000 high-resolution car damage photographs and over 9,000 annotated instances in six damage categories: dent, scratch, crack, glass shatter, lamp broken and tire flat. COCO-style annotations include bounding boxes and polygon contours. The paper describes an accompanying spreadsheet with metadata such as damage severity and shooting angle. Audit the actual release files and column definitions before using those metadata fields.

The paper's object size groups must not automatically be interpreted as repair severity or cost. A visual extent proxy is not a repair estimate.

## Required citation

Wang, X., Li, W., and Wu, Z. (2023). CarDD: A New Dataset for Vision-Based Car Damage Detection. IEEE Transactions on Intelligent Transportation Systems, 24(7), 7202–7214. https://doi.org/10.1109/TITS.2023.3258480
