"""Render the three diagnostic panels from CPU-generated CSVs. Optional plotting dependencies."""
import argparse
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as col
import pypdfium2 as pdfium


def plot(folder, out, fonts=None, serif=None):
    out.mkdir(parents=True, exist_ok=True)
    face = dict(R='Helvetica', B='Helvetica-Bold', T='Times-Bold')
    for keys, paths in [('RB', fonts), ('T', [serif] if serif else None)]:
        if paths:
            for key, path in zip(keys, paths):
                fm.registerFont(TTFont(key, str(path)))
                face[key] = key
    ink='#1A3041'; navy='#174B73'; blue=navy; gray='#385268'
    rule='#A4B6C1'; faint='#E2EAEE'; teal='#077969'; paper='#FFFFFF'
    W,H=900,447
    c=Canvas(str(out/'figure_2.pdf'),pagesize=(W/2,H/2),invariant=1,initialFontName=face['R'])
    c.scale(.5,.5)
    c.setTitle('Paired diagnostics on 100 Reasoning Gym prompts')
    c.setAuthor('Shiwan Zhao et al.')

    def t(x,y,s,n=17,k=ink,f='R',a='l',maxw=900):
        f=face[f];w=fm.stringWidth(s,f,n); x-=w*{'r':1,'l':0,'c':.5}[a]
        assert x>=0 and x+w<=W and w<=maxw,(s,x,w,maxw)
        c.setFillColor(col(k));c.setFont(f,n);c.drawString(x,H-y,s)
    def l(x,y,X,Y,k=rule,w=1,d=None):
        c.saveState();c.setStrokeColor(col(k));c.setLineWidth(w)
        if d:c.setDash(d)
        c.line(x,H-y,X,H-Y);c.restoreState()
    def dot(x,y,k,r=5,shape=0):
        c.setFillColor(col(k))
        if shape==1:c.rect(x-r,H-y-r,2*r,2*r,fill=1,stroke=0)
        else:c.circle(x,H-y,r,fill=1,stroke=0)
    def fig2(folder):
        with (folder/'figure_2.csv').open(newline='') as f:
            values={row['metric']:tuple(float(row[key]) for key in ('Base','ProRL')) for row in csv.DictReader(f)}
        with (folder/'figure_2c.csv').open(newline='') as f:
            row,=csv.DictReader(f)
            counts={name:int(n) for name,n in row.items()}
        if sum(counts[k] for k in ('base_only','both','prorl_only'))!=counts['selected_prefixes']:
            raise ValueError('Inconsistent prefix totals')
        for i in (0,1):
            assert abs(values['reach_pct'][i]*values['conditional_pct'][i]/100-values['joint_pct'][i])<1e-8
        # Use one legend for measured values in (a), (b) and schematic paths in (c).
        def rect(x,y,w,h,color):
            c.setFillColor(col(color)); c.rect(x,H-y-h,w,h,stroke=0,fill=1)
        def marker(x,y,i,r=5.5):
            if i:
                dot(x,y,teal,r,1);dot(x,y,paper,r-2.3,1)
            else:
                dot(x,y,blue,r)
        def stroke(x,y,X,Y,i):
            l(x,y,X,Y,teal if i else blue,2.55,[8,4] if i else None)
        for j,(xx,label,co) in enumerate([(337,'Base',blue),(463,'ProRL',teal)]):
            stroke(xx,12,xx+43,12,j)
            marker(xx+21.5,12,j,5.35)
            t(xx+53,17.5,label,16,co,'B')
        t(206,53,'(a) Answer coverage',18.5,navy,'T','c')
        t(666,53,'(b) Block reach and conditional success',18.5,navy,'T','c')
        l(424,41,424,249,faint,1.1)
        # Use a zero baseline and preserve the actual spacing of draw budgets.
        top,base=76,224
        def scale(v,limit):
            return base-(base-top)*v/limit
        for v in (0,10,20,30):
            y=scale(v,30)
            l(43,y,400,y,rule if v==0 else faint,1.3 if v==0 else 1)
            t(32,y+5,f'{v}%',14.5,gray,'R','r')
        xa=lambda k:81+(k-1)*18.7
        for k in (1,8,16):
            t(xa(k),249,('1 draw' if k==1 else f'{k} draws'),15.5,ink,'R','c')
        for i,kcol in enumerate((blue,teal)):
            pts=[(xa(k),scale(values[f'pass@{k}'][i],30),values[f'pass@{k}'][i]) for k in (1,8,16)]
            for (x,y,v),(xx,yy,vv) in zip(pts,pts[1:]):
                stroke(x,y,xx,yy,i)
            for j,(x,y,v) in enumerate(pts):
                if j<2:marker(x,y,i,5.5)
                offset=-13 if i else (24,29,29)[j]
                rect(x-30,y+offset-13,60,16,paper)
                t(x,y+offset,f'{v:.2f}%',15.5,kcol,'R','c')
        # At k=16, nest the symbols at their two measured coordinates.
        x=xa(16)
        marker(x,scale(values['pass@16'][1],30),1,8.5)
        marker(x,scale(values['pass@16'][0],30),0,4.4)

        # Matched estimates on a common percentage scale.
        xb=lambda v:650+v*3.2
        for tick in (0,20,40,60):
            x=xb(tick)
            l(x,76,x,224,faint,1)
            t(x,249,f'{tick}%',14.5,gray,'R','c')
        for j,(key,label) in enumerate([('reach_pct','Block frequency'),('conditional_pct','Conditional success'),('joint_pct','Joint probability')]):
            y=97+j*55
            t(447,y+5.1,label,15.5,ink,'R')
            left,right=values[key]
            l(xb(left),y,xb(right),y,'#8FA7AA',2.5)
            for i,kcol in enumerate((blue,teal)):
                v=values[key][i]
                xx=xb(v)
                marker(xx,y,i,5.7)
                xval=xx+(12 if i else -12)
                s=f'{v:.2f}%'
                w=fm.stringWidth(s,face['R'],15.5)
                rect(xval-3-(0 if i else w),y-9,w+6,18,paper)
                t(xval,y+5.1,s,15.5,kcol,'R','l' if i else 'r')
        l(xb(0),224,xb(60),224,rule,1.3)
        # The schematic is illustrative. The two summaries have distinct denominators.
        l(2,272,898,272,'#C5D4DB',1.1)
        t(450,304,'(c) Token-level support and reach',18.5,navy,'T','c')
        for x in [325,577]:l(x,326,x,431,'#D2DFE3',1)
        common='#555555'
        l(33,378,128,378,common,2.4)
        for i,y in enumerate([345,411]):
            stroke(128,378,216,y,i)
            stroke(216,y,293,y,i)
            marker(216,y,i,4.6);marker(293,y,i,5.55)
        for x in [33,128]:dot(x,378,common,5.2)
        t(33,403,'Prompt',15,ink,'R','c')
        t(128,354,'Shared token',15,ink,'R','c')
        t(244,383,'Distinct prefixes',15,gray,'R','c')
        t(451,339,'First-token edges',16,ink,'B','c')
        t(739,339,'Reachable counting prefixes',16,ink,'B','c')
        t(451,361,f"{counts['root_measured']} measured",15,gray,'R','c')
        t(739,361,f"{counts['selected_prefixes']} selected",15,gray,'R','c')
        for x,s,n,k in [(451,'Shared effective edges',counts['root_shared'],ink),(638,'Base only',counts['base_only'],blue),(739,'Both',counts['both'],ink),(840,'ProRL only',counts['prorl_only'],teal)]:
            t(x,400,str(n),25,k,'B','c')
            t(x,425,s,15,ink,'R','c')
        c.showPage();c.save()


    fig2(folder)
    with pdfium.PdfDocument(str(out/'figure_2.pdf')) as doc:
        doc[0].render(scale=3).to_pil().save(out/'figure_2.png')


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input',type=Path,default=root/'reproduced')
    cli.add_argument('--out',type=Path,default=root/'reproduced')
    cli.add_argument('--fonts',type=Path,nargs=2,metavar=('REGULAR_TTF','BOLD_TTF'))
    cli.add_argument('--serif-bold',type=Path,help='Optional bold serif font for panel titles')
    args=cli.parse_args()
    plot(args.input,args.out,args.fonts,args.serif_bold)
