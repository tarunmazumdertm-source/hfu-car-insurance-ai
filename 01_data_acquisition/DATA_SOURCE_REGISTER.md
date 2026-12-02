# Data source register

| Source | Content | Use | Access/licence | Current status |
|---|---|---|---|---|
| CarDD | Vehicle damage images, COCO boxes/polygon masks, six damage categories, accompanying metadata files | Visual segmentation and instance detection | Prior consent required; no sharing with third parties without written authorisation | Permission/download to be confirmed |
| Synthetic German claims | Team-generated controlled text templates | Code-path testing, controlled damage-type matching, GBERT NER prototype | Team-generated; label as synthetic | Script included |
| Manually annotated German claims | Human-labelled tokens/fields from an approved source | Reliable GBERT evaluation | Source and consent must be recorded | Not yet available |
| Verified severity annotations | Expert-defined visual severity labels | EfficientNet-B0 | Source/protocol must be recorded | Not yet audited |
| Simulated policy rules | Prototype rules | Demo routing only | Team-generated | Prototype default is fail-closed |

For every future source, record owner, version, date received, permission, licence, storage location, checksum, annotation schema and approved users. Do not copy data or model weights into GitHub unless the governing permission expressly allows it.
