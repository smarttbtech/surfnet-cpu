"""Generate the README timing chart from the six separate patch measurements."""
from report import ROOT,read
rows=[r for r in read('patches.csv') if r['study'] in ('main','transfer')]
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="480" viewBox="0 0 900 480">',
       '<title>CPU surface correction, elapsed seconds by papyrus patch</title>',
       '<rect width="900" height="480" fill="#fcfcfa" rx="14"/>',
       '<g font-family="system-ui, sans-serif" fill="#183538">']
def label(x,y,t,size=16,bold=400):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{t}</text>')
def bar(x,y,w,h,color):
    parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="3" fill="{color}"/>')
label(28,36,'CPU correction time per patch',23,650)
for x,name,color in [(485,'Reference','#60738c'),(645,'Fast','#087d66')]:
    bar(x,22,22,13,color)
    label(x+30,35,name)
for t in range(0,251,50):
    x=180+t*2.15
    label(x-6,73,str(t),13)
    bar(x,84,1,329,'#d7e1df')
label(751,73,'seconds',13)
for index,r in enumerate(rows):
    y=93+index*54
    label(27,y+13,('PHerc. 139' if index<4 else 'PHerc. 211'),13)
    label(27,y+34,r['case'],17,600)
    for k,color,shift in [('A_s','#60738c',0),('B_s','#087d66',20)]:
        sec=float(r[k])
        bar(180,y+shift,sec*2.15,14,color)
        label(round(188+sec*2.15),y+shift+12,f'{sec:.2f}',13)
    label(774,y+24,f"{float(r['ratio']):.2f}×",18,650)
label(28,452,'One shared CPU host. W059T0 was restarted. All six pairs matched in the saved fields.',15)
parts.append('</g></svg>')
(ROOT/'timings.svg').write_text('\n'.join(parts)+'\n')
