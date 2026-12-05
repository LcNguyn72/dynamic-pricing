from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
here=Path(__file__).resolve().parent/'render'
files=sorted(here.glob('final-*.png'))
for first in range(0,len(files),20):
    batch=files[first:first+20]
    sheet=Image.new('RGB',(1250,5*470),'#dddddd')
    draw=ImageDraw.Draw(sheet)
    for j,path in enumerate(batch):
        im=Image.open(path).convert('RGB'); im.thumbnail((300,440))
        x=(j%4)*312+(300-im.width)//2;y=(j//4)*470+20
        sheet.paste(im,(x,y));draw.text(((j%4)*312+6,(j//4)*470+3),path.stem,fill='black')
    sheet.save(here/f'contact-{first//20+1}.png')
