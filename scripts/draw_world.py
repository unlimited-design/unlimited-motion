"""Rebuild the original woodcut scenery for Last Light, using a fixed drawing seed."""
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]/"assets/world"
W,H=2560,540
rng=random.Random(1847)


def path(d, fill, extra=""):
    return f'<path d="{d}" fill="{fill}" {extra}/>'


def line(d, color, width=1, extra=""):
    return path(d,"none",f'stroke="{color}" stroke-width="{width}" {extra}')


def circle(x,y,r,fill,extra=""):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" {extra}/>'


def save(name,items,w=W):
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{H}" viewBox="0 0 {w} {H}">\n'
    (OUT/(name+".svg")).write_text(svg+"\n".join(items)+"\n</svg>\n",encoding="utf-8")


def pine(x,y,height,color,lit=None):
    pts=[(0,-100),(4,-80),(2,-80),(11,-64),(7,-64),(17,-49),(12,-49),
         (24,-31),(17,-32),(31,-12),(10,-16),(3,-14),(3,0),(-3,0),(-3,-14),
         (-27,-10),(-16,-28),(-22,-27),(-10,-45),(-16,-43),(-6,-65),(-9,-62),(-2,-85)]
    d="M"+" ".join(f"{a},{b}" for a,b in pts)+"Z"
    art=path(d,color)
    if lit:
        art+=path("M0 -93L3 -75 0 -69 8 -61 3 -60 13 -47 3 -51 11 -37 1 -41 15 -23 -2 -29Z",lit)
    return f'<g transform="translate({x:.1f} {y:.1f}) scale({height/100:.3f})">{art}</g>'


def sky():
    a=['''<defs><linearGradient id="d" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#568997"/><stop offset=".42" stop-color="#b8c1ad"/><stop offset=".78" stop-color="#f1c994"/><stop offset="1" stop-color="#dcab7d"/></linearGradient></defs>''',
       '<rect width="1200" height="540" fill="url(#d)"/>']
    sx,sy=666,141
    a+=[circle(sx,sy,81,"#f4d69e"),circle(sx,sy,75,"#fbe1ac")]
    for rad in (92,98,121):
        a.append(circle(sx,sy,rad,"none",f'stroke="#f4d6a2" stroke-width=".7" opacity=".64"'))
    for j in range(90):
        th=j*math.tau/90
        r=98 if j%5 else 102
        x,y=sx+math.cos(th)*r,sy+math.sin(th)*r
        x1,y1=sx+math.cos(th)*105,sy+math.sin(th)*105
        a.append(line(f"M{x:.1f} {y:.1f}L{x1:.1f} {y1:.1f}","#eace9e",.65))
    for _ in range(55):
        x,y=rng.randrange(1150),rng.randrange(12,195)
        if (x-sx)**2+(y-sy)**2>140**2:
            a.append(circle(x,y,rng.uniform(.4,1.2),"#f8e4ba",'opacity=".65"'))
    for x,y,s in [(160,112,1.15),(425,163,.7),(721,165,1.3),(922,69,.72),(48,205,1.4)]:
        a.append(f'<g transform="translate({x} {y}) scale({s})" opacity=".56">'+
                 path("M-87 3Q-58 0 -42 0Q-22 -15 0 -7Q17 -23 41 -9Q51 -9 59 -3L92 1 48 3ZM-55 8L35 5 61 7Z","#f6dbaf")+'</g>')
    save("sky",a,1200)


def mountains():
    a=[]
    for i in range(14):
        x=i*206-125
        y=rng.randrange(97,184)
        foot=323
        a.append(path(f"M{x-192} {foot}L{x-102} {y+80} {x-81} {y+71} {x-46} {y+33} {x-29} {y+22} {x} {y} {x+19} {y+17} {x+31} {y+19} {x+64} {y+58} {x+84} {y+65} {x+196} {foot}Z","#74969a"))
        a.append(path(f"M{x} {y}l19 17 12 2 34 40 19 6 82 97-80-48-23-25-8 6-19-28-6 4-17-30-11-7Z","#63878f"))
        a.append(path(f"M{x-80} {y+72}l35-40 16-11 29-21 18 17 13 3 19 23-28-12-5 1-17-17-10 16-4-7-17 20-8-1Z","#ced0b6"))
        for _ in range(16):
            v=rng.uniform(.1,.92)
            xx=x-150*v; yy=y+8+v*128+rng.randrange(6,22)
            a.append(line(f"M{xx:.0f} {yy:.0f}l-13 13 -6 2 -16 16","#9aada8",1))
    save("ranges",a)


def valley():
    a=[]
    for j,(baseline,color) in enumerate([(279,"#91aaa0"),(307,"#6c928c"),(330,"#527d7e")]):
        pts=[(i,baseline+21*math.sin(i/103+j)+8*math.sin(i/39+j)) for i in range(-20,W+31,15)]
        a.append(path("M"+" ".join(f"{x} {y:.1f}" for x,y in pts)+f"L{W} 540 0 540Z",color))
        for x,y in pts[::2]:
            a.append(pine(x,y+3,rng.uniform(7,16),color))
    a.append(path(f"M0 337Q260 317 449 332T955 329T1440 334T2100 330L{W} 325V540H0Z","#99b0a3"))
    for _ in range(270):
        x,y=rng.randrange(W),rng.randrange(335,395)
        a.append(line(f"M{x} {y}l{rng.randrange(4,58)} -1","#d5c9a7",rng.choice([.6,.9,1.2])))
    # The far shore has its own landmark so camera travel reads even in silhouette.
    for x,y,s in [(239,301,.69),(525,305,.38),(922,305,.51),(1418,304,.55),(1966,308,.47)]:
        art=path("M-73 0V-14H-43V-44L-32 -63 -22 -44V-16H-9V-76L2 -99 12 -76V-25H26V-46L35 -59 41 -46V-19L66 -17V0Z","#52787b")
        art+=line("M1 -99v-12l14 5-14 4","#54777b",1.3)
        art+=path("M-3 -54q4-8 7 0v9h-7zM-35 -38h4v9h-4z","#d1be96")
        a.append(f'<g transform="translate({x} {y}) scale({s})">{art}</g>')
    save("lake",a)


def wood():
    a=[]
    for x in range(-30,W+40,15):
        y=396+16*math.sin(x/116)
        a.append(pine(x,y,rng.uniform(24,66),rng.choice(["#628a80","#74958a","#658d86"])))
    # An old aqueduct, seen across the water.
    a.append(path("M290 337Q561 302 884 325L886 334Q561 311 290 346Z","#66817c"))
    for x in range(311,880,44):
        y=319+((x-600)/110)**2*2
        a.append(path(f"M{x} {y:.1f}h42v58h-6v-26q-13-34-29 0v26h-7Z","#6b8580"))
    for cx in [42,184,925,1065,1860,2210,2440]:
        for _ in range(4):
            x=cx+rng.randrange(-40,41)
            a.append(pine(x,421+rng.randrange(-8,8),rng.randrange(63,154),"#3f6869","#577f73"))
    save("wood",a)


def ground():
    a=[path(f"M0 401Q200 395 380 403T770 402T1200 399T1700 403T2120 398L{W} 401V540H0Z","#5c7866"),
       path(f"M0 420Q200 410 400 420T800 417T1230 416T1690 417T2150 417L{W} 415V527H0Z","#c49d70"),
       path(f"M0 436Q220 424 463 434T949 431T1390 431T1890 430T2320 431L{W} 430V463H0Z","#dec195"),
       path(f"M0 473Q237 461 482 469T970 465T1460 467T1940 468T2370 466L{W} 466V540H0Z","#9a946d"),
       path(f"M0 491Q270 466 503 485T944 482T1430 484T1913 482T2330 482L{W} 480V540H0Z","#637762")]
    for _ in range(2100):
        x,y=rng.randrange(W),rng.randrange(400,515)
        width=rng.randrange(2,19)
        color=("#8c916b" if y<418 else "#bf9e73" if y<461 else "#878a66")
        a.append(path(f"M{x} {y}l{width} -1 -3 1Z",color))
    for _ in range(210):
        x,y=rng.randrange(W),rng.choice([rng.randrange(404,421),rng.randrange(471,509)])
        a.append(path(f"M{x} {y}l-3 -5 4 3 2 -6 1 6 4 -2 -2 4Z",rng.choice(["#879568","#536f5b","#afaa79"])))
    save("road",a)


def observatory():
    a=[]
    # A brass meridian instrument resting on a masonry pier.
    for x,y,s in [(1525,431,1.),(2210,416,.54)]:
        art=path("M-84 0l11-9h120l15 9-11 4H-78Z","#847b67")
        art+=path("M-54 -8l9-11h68l14 11ZM-34 -20l6-12h38l8 12Z","#d8bc8e")
        art+=path("M-29 -30l8-79h26l8 79Z","#9e886c")
        art+=path("M-20 -31l8-74h12l-2 74Z","#c7ae83")
        art+=path("M-42 -103l5-10h52l6 10-8 6h-48Z","#586662")
        art+=path("M-35 -111l17-24h17l17 24Z","#b79059")
        for r,col,wt in [(66,"#405e5e",7),(66,"#d0aa6c",3),(57,"#a48251",2),(48,"#d6b477",1)]:
            art+=circle(-10,-179,r,"none",f'stroke="{col}" stroke-width="{wt}"')
        for i in range(48):
            th=i*math.tau/48
            a1=65
            a2=57 if i%4==0 else 62
            art+=line(f"M{-10+a1*math.cos(th):.2f} {-179+a1*math.sin(th):.2f}L{-10+a2*math.cos(th):.2f} {-179+a2*math.sin(th):.2f}","#d1ae70",1.3)
        art+='<ellipse cx="-10" cy="-179" rx="27" ry="67" transform="rotate(-38 -10 -179)" stroke="#55645c" stroke-width="6" fill="none"/>'
        art+='<ellipse cx="-10" cy="-179" rx="27" ry="67" transform="rotate(-38 -10 -179)" stroke="#dcba7e" stroke-width="2" fill="none"/>'
        art+=line("M-66 -138L46 -220","#645e4c",4)
        art+=path("M-16 -179l6-10 7 10-7 10Z","#efd096")
        art+=path("M-14 -243l4-15 5 15-5 6Z","#d3af6c")
        a.append(f'<g transform="translate({x} {y}) scale({s})">{art}</g>')
    # Two short markers frame the departure. Each belongs to the road plane.
    for x in [173,687,1145,1980]:
        a.extend([path(f"M{x} 421l2-27 5-3 3 29Z","#5a685e"),path(f"M{x} 397l2-6 6 0 1 6Z","#f1c47d")])
    save("meridian",a)


def foreground():
    a=[]
    for x in range(-10,W+20,10):
        y=512+11*math.sin(x/55)+9*math.cos(x/79)
        a.append(path(f"M{x-10} 540V{y:.1f}l9 5 -2-10 9 8 6-12 0 14 7-4V540Z","#345959"))
    for _ in range(175):
        x=rng.randrange(W)
        h=rng.randrange(9,50)
        y=rng.randrange(512,550)
        a.append(line(f"M{x} {y}q2 {-h//2} {-h//6} {-h}","#315757",1.8))
        a.append(path(f"M{x} {y-h//3}q-14 -2 -18 -17 15 5 18 17ZM{x} {y-h//2}q13 -5 14 -15 -12 5 -14 15Z","#3f6059"))
    for x in [12,1020,1974,2522]:
        a.append(pine(x,556,170,"#2b5153","#3c615c"))
    # Passing close to a ruined gate briefly hides the runner; its arch leaves the sky open.
    for x,y,s in [(92,469,.91),(930,488,.65)]:
        stone=path("M-28 0l3-10h44l8 10Z","#425959")
        stone+=path("M-15 -9l4-187 20-2 5 188Z","#536665")
        stone+=path("M-11 -11l5-177 7-1 1 178Z","#798477")
        stone+=path("M-19 -188l-4-9 7-7h30l7 7-3 9Z","#506763")
        stone+=path("M-16 -202v-18l13-10 14 9 3 19Z","#6c7b6d")
        stone+=path("M-7 -230l5-12 6 12Z","#d6b073")
        stone+=line("M-9 -190l17 -2 M-11 -111l20 -2 M-14 -52l24 -4","#9a9a80",1.2)
        stone+=line("M5 -193L82 -187","#424f4a",4)
        stone+=line("M7 -161l50 -28","#485954",2.4)
        stone+=path("M28 -189l42 3-2 48-17 14-9-9-12 2Z","#386769")
        stone+=path("M32 -186l3 49 8-1 8 8 13-10 2-43-4 42-11 7-8-8-7 1Z","#adab7d")
        stone+=path("M50 -179l2 12 9 3-9 2-3 13-2-13-9-3 9-2Z","#e0c891")
        a.append(f'<g transform="translate({x} {y}) scale({s})">{stone}</g>')
    save("verge",a)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for draw in (sky,mountains,valley,wood,ground,observatory,foreground):
        draw()
