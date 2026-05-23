
import os,io,random,requests
from PIL import Image,ImageDraw
from config import HF_API_KEY

API="https://router.huggingface.co/hf-inference/models/facebook/detr-resnet-101"
path=input("image path:")
if not os.path.exists(path):
    exit("file not found error 404")
img_bytes=open(path,"rb").read()
r=requests.post(API,headers={"Authorization":f"Bearer {HF_API_KEY}"},data=img_bytes)
if r.status_code!=200:
    exit("error "+r.text)
img=Image.open(io.BytesIO(img_bytes)).convert("RGB")
Draw=ImageDraw.Draw(img)
counts={}
for d in r.json():
    if d["score"]<0.5:
        continue
    b=d["box"]
    x1,y1,x2,y2=b["xmin"],b["ymin"],b["xmax"],b["ymax"]
    color=tuple(random.randint(0,255)for i in range(3))
    Draw.rectangle([x1,y1,x2,y2],outline=color,width=3)
    Draw.text((x1,y1-15),d["label"],fill=color)
    counts[d["label"]]=counts.get(d["label"],0)+1
img.save("OUTPUT.JPG")
print("saved as output.png")
for k,v in counts.items():
    print(k,":",v)
    