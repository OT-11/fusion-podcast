from PIL import Image, ImageDraw, ImageFont, ImageFilter
import math
S=3000; img=Image.new('RGB',(S,S),(14,26,48)); d=ImageDraw.Draw(img)
cx,cy,R=S//2,1250,820
glow=Image.new('RGB',(S,S),(0,0,0)); g=ImageDraw.Draw(glow)
# detector ring blocks
for i in range(48):
    a=2*math.pi*i/48; w=0.055
    pts=[(cx+r*math.cos(a+s*w),cy+r*math.sin(a+s*w)) for r,s in ((R,-1),(R+120,-1),(R+120,1),(R,1))]
    d.polygon(pts,fill=(36,58,96))
# CT fan beam (amber) from top-left
src=(cx-R*math.cos(math.radians(40)),cy-R*math.sin(math.radians(40)))
for k in range(-6,7):
    ang=math.radians(40)+k*0.045; end=(src[0]+2*R*math.cos(ang),src[1]+2*R*math.sin(ang))
    d.line([src,end],fill=(120,90,40),width=6)
# body ellipse
d.ellipse([cx-470,cy-330,cx+470,cy+330],outline=(235,226,205),width=14)
# line of response (teal) with two photons
a=math.radians(-18); p1=(cx-(R+60)*math.cos(a),cy-(R+60)*math.sin(a)); p2=(cx+(R+60)*math.cos(a),cy+(R+60)*math.sin(a))
g.line([p1,p2],fill=(60,220,200),width=40); 
for p in (p1,p2): g.ellipse([p[0]-90,p[1]-90,p[0]+90,p[1]+90],fill=(80,255,230))
g.ellipse([cx-150-60,cy+40-60,cx-150+60,cy+40+60],fill=(255,120,80))
glow=glow.filter(ImageFilter.GaussianBlur(40)); img=Image.blend(img,Image.eval(img,lambda v:v),1)
from PIL import ImageChops; img=ImageChops.add(img,glow)
d=ImageDraw.Draw(img)
d.line([p1,p2],fill=(160,255,240),width=14)
for p in (p1,p2): d.ellipse([p[0]-45,p[1]-45,p[0]+45,p[1]+45],fill=(220,255,250))
d.ellipse([cx-150-38,cy+40-38,cx-150+38,cy+40+38],fill=(255,170,120))
f1=ImageFont.truetype('/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf',330) if False else ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',380)
f2=ImageFont.truetype('/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf',120)
t='FUSION'; w=d.textlength(t,font=f1); d.text(((S-w)/2,2220),t,font=f1,fill=(240,232,212))
t2='CT  ×  MOLECULAR IMAGING'; w=d.textlength(t2,font=f2); d.text(((S-w)/2,2660),t2,font=f2,fill=(110,215,200))
img.save('cover.jpg',quality=88); img.resize((600,600)).save('/tmp/cover_small.png')
