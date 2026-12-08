"""Dependency-free SVG output for Q2. Render only supplied numerical evidence."""
from html import escape

COLORS=("#3b6490","#ca842d","#408879","#9c5c79","#7f883d","#6b6b6b","#9a623e","#6372ae")


class SVG:
    def __init__(self,width,height,title):
        self.width,self.height=width,height
        self.items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                    f'<rect width="{width}" height="{height}" fill="white"/>',
                    '<g font-family="sans-serif" font-size="13" fill="#222">']
        self.text(width/2,30,title,size=18)

    def text(self,x,y,value,*,size=13,anchor="middle",color="#222"):
        self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')

    def rect(self,x,y,w,h,color,stroke="none"):
        self.items.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}" stroke="{stroke}"/>')

    def line(self,x1,y1,x2,y2,color="#888",width=1,dash=None):
        d=f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"{d}/>')

    def polyline(self,points,color):
        p=" ".join(f"{x:.3f},{y:.3f}" for x,y in points)
        self.items.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')

    def save(self,path):
        with path.open("x",encoding="utf-8") as f:
            f.write("\n".join(self.items+["</g>","</svg>"])+"\n")


def axes(g,left,top,w,h,ymax=1):
    def px(x):return left+w*x
    def py(y):return top+h*(1-y/ymax)
    for i in range(6):
        y=i*ymax/5
        g.line(left,py(y),left+w,py(y),"#e5e5e5")
        g.text(left-10,py(y)+4,f"{y:.2f}",anchor="end",size=11)
    g.line(left,top,left,top+h,"#333")
    g.line(left,top+h,left+w,top+h,"#333")
    return px,py


def legend(g,items,x,y,step=24):
    for i,(label,color) in enumerate(items):
        g.rect(x,y+i*step-10,18,10,color)
        g.text(x+25,y+i*step,label,anchor="start",size=12)


def render_plots(out,val_rows,curve_rows,ros_summary,names,short,labels):
    vals={r["model"]:r for r in val_rows}
    g=SVG(1120,600,"Fixed validation confusion matrices (n=158)")
    for k,(name,abbr) in enumerate(zip(names,short)):
        x=25+(k%4)*280;y=65+(k//4)*262
        g.text(x+130,y,abbr,size=16)
        for j,label in enumerate(labels):
            g.text(x+100+j*70,y+25,label,size=11)
        for i,a in enumerate(labels):
            g.text(x+50,y+68+i*70,a,anchor="end",size=11)
            for j,b in enumerate(labels):
                count=int(vals[name][f"true_{a}_pred_{b}"])
                # Fixed intensity scale 0..105 shared by all eight matrices.
                t=min(1,max(0,count/105))
                rgb=tuple(round(248+(end-248)*t) for end in (47,100,153))
                color="#%02x%02x%02x"%rgb
                g.rect(x+65+j*70,y+29+i*70,70,70,color,"white")
                g.text(x+100+j*70,y+71+i*70,count,size=16,color="white" if t>.6 else "#222")
        g.text(x+135,y+189,"Predicted class",size=11)
        g.text(x+135,y+207,"Rows = actual class",size=11)
    g.save(out/"validation_confusion.svg")

    for kind,file,xlabel,ylabel,area in (
        ("ROC","roc.svg","False positive rate","True positive rate","roc_auc"),
        ("PR","pr.svg","Recall","Precision","pr_auc")):
        g=SVG(850,520,f"Validation {kind} (RB positive)")
        px,py=axes(g,85,60,490,390)
        for i in range(6):
            x=i/5
            g.line(px(x),60,px(x),450,"#eee")
            g.text(px(x),469,f"{x:.1f}",size=11)
        g.text(330,495,xlabel)
        g.text(85,48,ylabel,anchor="start",size=12)
        if kind=="ROC":
            g.line(px(0),py(0),px(1),py(1),"#888",1,"5 4")
            reference="Chance diagonal"
        else:
            g.line(px(0),py(53/158),px(1),py(53/158),"#888",1,"5 4")
            reference="RB prevalence = 53/158"
        entries=[]
        for i,(name,abbr) in enumerate(zip(names,short)):
            rr=[r for r in curve_rows if r["model"]==name and r["curve"]==kind]
            if not rr:raise ValueError("Missing curve "+name)
            g.polyline([(px(r["x"]),py(r["y"])) for r in rr],COLORS[i])
            entries.append((f'{abbr}: {vals[name][area]:.3f}',COLORS[i]))
        legend(g,entries,610,95)
        g.line(610,300,628,300,"#888",1,"5 4")
        g.text(635,304,reference,anchor="start",size=11)
        g.save(out/file)

    g=SVG(1040,470,"Fixed validation scores")
    px,py=axes(g,70,65,930,320)
    fields=("accuracy","macro_f1","NRB_recall","RB_recall")
    for i,(name,abbr) in enumerate(zip(names,short)):
        center=(i+.5)/len(names)
        for j,k in enumerate(fields):
            y=vals[name][k];x=px(center)+(j-2)*20
            g.rect(x,py(y),18,py(0)-py(y),COLORS[j])
        g.text(px(center),406,abbr,size=12)
    for j,(label,col) in enumerate(zip(("Accuracy","Macro F1","NRB recall","RB recall"),COLORS)):
        g.rect(125+j*215,438,15,10,col)
        g.text(146+j*215,447,label,anchor="start",size=12)
    g.save(out/"validation_metrics.svg")

    g=SVG(900,460,"Paired 10-fold CV: Logistic Regression")
    px,py=axes(g,70,65,790,310,1.2)
    summary={r["arm"]:r for r in ros_summary}
    fields=("accuracy","macro_f1","balanced_accuracy","NRB_recall","RB_recall")
    for i,(k,label) in enumerate(zip(fields,("Accuracy","Macro F1","Balanced acc.","NRB recall","RB recall"))):
        center=px((i+.5)/len(fields))
        for j,arm in enumerate(("original","oversampled")):
            row=summary[arm];m=row[k+"_mean"];sd=row[k+"_sd"]
            x=center+(j-1)*42
            g.rect(x,py(m),40,py(0)-py(m),COLORS[j])
            mid=x+20
            g.line(mid,py(m-sd),mid,py(m+sd),"#222")
            for end in (m-sd,m+sd):g.line(mid-5,py(end),mid+5,py(end),"#222")
        g.text(center,398,label,size=12)
    g.rect(260,430,18,10,COLORS[0]);g.text(286,440,"Original",anchor="start")
    g.rect(480,430,18,10,COLORS[1]);g.text(506,440,"Oversampled",anchor="start")
    g.text(450,420,"Error bars: sample SD across ten folds",size=11)
    g.save(out/"imbalance_comparison.svg")
