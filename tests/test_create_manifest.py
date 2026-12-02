import json, subprocess, sys
from pathlib import Path
from PIL import Image

def test_manifest_writes_merged_annotations_and_groups_exact_duplicates(tmp_path):
    root=tmp_path/"images"; root.mkdir()
    images=[]; anns=[]
    for i in range(6):
        Image.new("RGB",(24,24),(i*25,30,40)).save(root/f"a{i}.jpg")
        images.append({"id":i+1,"file_name":f"a{i}.jpg"})
    # Add a byte-identical duplicate of image 1 under a different file name/id.
    (root/"duplicate.jpg").write_bytes((root/"a0.jpg").read_bytes())
    images.append({"id":7,"file_name":"duplicate.jpg"})
    data={"images":images,"categories":[{"id":1,"name":"dent"}],"annotations":[]}
    ann=tmp_path/"ann.json"; ann.write_text(json.dumps(data))
    out=tmp_path/"manifest.csv"; merged=tmp_path/"merged.json"
    script=Path(__file__).parents[1]/"scripts"/"create_manifest.py"
    subprocess.run([sys.executable,str(script),"--annotations",str(ann),"--images-dir",str(root),"--output",str(out),"--merged-json",str(merged)],check=True)
    assert out.exists() and merged.exists()
    import pandas as pd
    df=pd.read_csv(out)
    assert set(df.split)=={"train","val","test"}
    assert df.groupby("sha256").split.nunique().max()==1
    assert len(df)==7
