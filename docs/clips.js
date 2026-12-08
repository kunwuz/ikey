/* Identifiable Key: the six clips. Every clip is a pure function draw(g, t) on a 1280 x 720 stage, t in seconds. Data: window.D (data.js). */
const C = { bg:"#0C0D12", ink:"#F5F2EB", mute:"#8C8F9C", line:"#2A2C37", a:"#FFB23E", b:"#6FA8FF", panel:"#14161D" };
const FONT = '"Avenir Next", Avenir, "Segoe UI", system-ui, sans-serif', W = 1280, H = 720;
const clamp = (x,a=0,b=1) => Math.max(a, Math.min(b, x)), seg = (t,a,b) => clamp((t-a)/(b-a)), ease = x => x<.5 ? 4*x*x*x : 1-Math.pow(-2*x+2,3)/2, out = x => 1-Math.pow(1-x,3), E = (t,a,b) => ease(seg(t,a,b)), lerp = (a,b,p) => a+(b-a)*p;
const hex = h => [1,3,5].map(i => parseInt(h.slice(i,i+2),16)), mix = (c,d,p) => { const x=hex(c), y=hex(d); return `rgb(${x.map((v,i)=>Math.round(lerp(v,y[i],p))).join(",")})`; };
function rng(seed){ let s=seed>>>0; return () => { s=(s+0x6D2B79F5)|0; let x=Math.imul(s^s>>>15,1|s); x=x+Math.imul(x^x>>>7,61|x)^x; return ((x^x>>>14)>>>0)/4294967296; }; }
function text(g, s, x, y, o={}){ g.save(); g.globalAlpha *= o.alpha ?? 1; g.font = `${o.weight||500} ${o.size||30}px ${FONT}`; g.textAlign = o.align||"left"; g.textBaseline = o.base||"alphabetic"; g.fillStyle = o.color||C.ink; g.fillText(s, x, y); const w = g.measureText(s).width; g.restore(); return w; }
function measure(g, s, size, weight=500){ g.save(); g.font = `${weight} ${size}px ${FONT}`; const w = g.measureText(s).width; g.restore(); return w; }
function rr(g,x,y,w,h,r){ g.beginPath(); g.roundRect(x,y,w,h,r); }
function wrap(g, s, max, size, weight){ const L=[]; let cur=""; for (const w of s.split(" ")){ const n = cur ? cur+" "+w : w; if (measure(g,n,size,weight) > max && cur){ L.push(cur); cur = w; } else cur = n; } if (cur) L.push(cur); return L; }
/* captions: [[start, text], ...]; the current one at the bottom, centred, fading between */
function caption(g, t, list, y=664, size=40){ list.forEach(([s,txt],i) => { const e = i+1<list.length ? list[i+1][0] : 1e9, al = Math.min(seg(t,s,s+.35), 1-seg(t,e-.25,e)); if (al>0 && txt) text(g, txt, W/2, y + (1-out(seg(t,s,s+.35)))*8, {size, weight:600, align:"center", alpha:al}); }); }
function clear(g){ g.globalAlpha = 1; g.globalCompositeOperation = "source-over"; g.fillStyle = C.bg; g.fillRect(0,0,W,H); }

/* ---------- co-activation table: pos(i) gives the slot of axis i */
const TB = () => D.table, START = () => { const s = []; TB().own.forEach((i,k) => s[i]=k); return s; };
function drawTable(g, M, x, y, size, color, pos, reveal=1, alpha=1, hot=-1){
  const n = TB().n, c = size/n, vm = TB().vmax; g.save(); g.globalAlpha = alpha; g.strokeStyle = C.line; g.lineWidth = 1; g.strokeRect(x-.5,y-.5,size+1,size+1); g.fillStyle = color;
  for (let i=0;i<n;i++) for (let j=0;j<n;j++){ let v = clamp(M[i][j]/vm); if (v<.03) continue; if (reveal<1){ const h = (Math.abs(Math.sin(i*127.1+j*311.7)*43758.5453)%1); v *= clamp((reveal*1.35-h)*3.2); if (v<.03) continue; }
    g.globalAlpha = alpha*Math.pow(v,.75)*(hot>=0 && hot!==i && hot!==j ? .38 : 1); g.fillRect(x+pos(j)*c, y+pos(i)*c, c+.35, c+.35); }
  g.restore();
}
function sorter(p){ const n = TB().n, s = START(); return i => { const d = (i/n)*.55, q = ease(clamp((p-d)/.45)); return lerp(s[i], i, q); }; }
function similarity(pos){ const n = TB().n, o = [...Array(n).keys()].sort((x,y)=>pos(x)-pos(y)), A=TB().A, B=TB().B; let sx=0,sy=0,xx=0,yy=0,xy=0,k=0; for (let i=0;i<n;i++) for (let j=0;j<n;j++) if (i!==j){ const a=A[i][j], b=B[o[i]][o[j]]; sx+=a; sy+=b; xx+=a*a; yy+=b*b; xy+=a*b; k++; } return (xy-sx*sy/k)/Math.sqrt((xx-sx*sx/k)*(yy-sy*sy/k)); }

/* ================= 0. opening */
const clip0 = { id:"0_opening", dur:14.5, poster:13.5, draw(g,t){ clear(g);
  const S=360, cy=170, xa=320-S/2, xb=960-S/2, join=E(t,9.6,11), cxA=lerp(xa,640-S/2,join), cxB=lerp(xb,640-S/2,join), end=E(t,11.7,12.7);
  const L = 1-seg(t,9.6,10.2); text(g,"Qwen",320,118,{size:34,weight:600,color:C.a,align:"center",alpha:L*seg(t,.1,.6)}); text(g,"Mistral",960,118,{size:34,weight:600,color:C.b,align:"center",alpha:L*seg(t,.1,.6)});
  g.save(); g.globalAlpha = L*seg(t,.3,.9); g.strokeStyle = "#4A4D5C"; g.setLineDash([3,9]); g.lineWidth=2; g.beginPath(); g.moveTo(640,150); g.lineTo(640,560); g.stroke(); g.restore();
  const al = seg(t,.4,1)*(1-seg(t,3.1,3.9)); if (al>0) [["qa",320,C.a],["mb",960,C.b]].forEach(([k,x,col]) => { const N = D.names[k], lh=50, off=t*62; for (let i=-1;i<10;i++){ const idx = Math.floor(off/lh)+i+1, y = cy+30+(i*lh)-(off%lh)+lh, f = Math.min(seg(y,cy-5,cy+70), 1-seg(y,cy+S-60,cy+S+10)); if (f>0) text(g, N[((idx%N.length)+N.length)%N.length], x, y, {size:27,align:"center",color:mix(C.ink,col,.35),alpha:al*f}); } });
  const rv = seg(t,3.2,4.9); if (rv>0){ const sx = lerp(1,.56,end), s2=S*sx, dx=(S-s2)/2, yy = lerp(cy,96,end); g.save(); g.globalCompositeOperation=C.blend||"lighter"; drawTable(g,TB().A,cxA+dx,yy,s2,mix(C.a,"#FFFFFF",join*.35),i=>i,rv,1); drawTable(g,TB().B,cxB+dx,yy,s2,mix(C.b,"#FFFFFF",join*.35),sorter(seg(t,6.1,9.2)),rv,1); g.restore(); }
  if (end>0){ text(g,"Identifiable Key",640,418+(1-end)*14,{size:92,weight:700,align:"center",alpha:end}); text(g,"Align LLMs with zero paired data.",640,492,{size:38,color:C.mute,align:"center",alpha:E(t,12.3,13.1)}); }
  caption(g,t,[[.3,"Two LLMs. No shared data."],[3.2,"Each one hides a pattern."],[6,"It’s the same pattern, just scrambled."],[9.4,"Unscramble it, and they line up."],[11.6,""]]);
}};

/* ================= 1. one model shows its own axes (real names of Qwen-7B along three of its axes) */
const clip1 = { id:"1_axes", dur:12, poster:10.5, draw(g,t){ clear(g);
  const P = D.cloud.qwen7.P, n=P.length, m=E(t,3.6,5.4), yaw = lerp(t*.55, .78+Math.sin((t-5)*.5)*.16, m), r=rng(11), cx=640, cy=lerp(318,420,m), sc=lerp(74,42,m);
  const gauss = () => Math.sqrt(-2*Math.log(r()+1e-9))*Math.cos(6.28318*r());
  const proj = (x,y,z) => { const X=x*Math.cos(yaw)-y*Math.sin(yaw), Y=x*Math.sin(yaw)+y*Math.cos(yaw); return [cx+X*sc*1.02, cy-z*sc*.92+Y*sc*.36, Y]; };
  const ord=[0,1,2], cols=C.spikes||["#FFB23E","#FF7A5C","#FFE08A"], cream=C.cream||"#FFCF87", lit=[E(t,5.8,6.5),E(t,6.7,7.4),E(t,7.6,8.3)];
  for (let i=0;i<n;i++){ const q=[gauss(),gauss(),gauss()], p=P[i].map(v=>clamp(v,-4,10)), x=lerp(q[0],p[0],m), y=lerp(q[1],p[1],m), z=lerp(q[2],p[2],m); const [X,Y,d]=proj(x,y,z); let col=cream, al=.34, s=2.1; for (const c of ord) if (m>.5 && p[c]>2.6){ col=mix(cream,cols[c],lit[c]); al=lerp(.45,.95,lit[c]); s=lerp(2.2,3.6,lit[c]); } g.globalAlpha=al; g.fillStyle=col; g.beginPath(); g.arc(X,Y,s*1.25,0,6.29); g.fill(); }
  g.globalAlpha=1; const lab=[["towns","King of Prussia, Pennsylvania"],["species","Fritillaria meleagris"],["royalty","Isabella of England"]];
  ord.forEach(c => { if (lit[c]<=0) return; const e=[0,0,0]; e[c]=(c===2?7.4:8.6)*lit[c]; const o=proj(0,0,0), p=proj(...e); g.save(); g.globalAlpha=.85*lit[c]; g.strokeStyle=cols[c]; g.lineWidth=2.5; g.beginPath(); g.moveTo(o[0],o[1]); g.lineTo(p[0],p[1]); g.stroke(); g.restore(); const al = p[0]<560?"right":p[0]>720?"left":"center", dx = al==="right"?-16:al==="left"?34:0, dy = al==="center"?-48:-2; text(g,lab[c][0],p[0]+dx,p[1]+dy,{size:40,weight:700,color:cols[c],align:al,alpha:lit[c]}); text(g,lab[c][1],p[0]+dx,p[1]+dy+34,{size:25,color:C.soft||"#B9BBC6",align:al,alpha:lit[c]}); });
  text(g,"real data: names inside Qwen",40,52,{size:22,color:C.mute,alpha:m});
  caption(g,t,[[.2,"A shapeless cloud has no up or down."],[3.5,"But inside an LLM, concepts stick out."],[8.4,"So every model reveals its own concepts."]]);
}};

/* ================= 2. unscramble */
const clip2 = { id:"2_unscramble", dur:15.5, poster:8.2, draw(g,t){ clear(g);
  const S=392, y=130, xa=70, xb=W-70-S, p=seg(t,4.6,8.2), pos=sorter(p), sim=similarity(i=>pos(i)), rows=D.showRows, w=1.35, hi=Math.floor((t-8.7)/w), hot = t>8.7 && hi<rows.length ? rows[hi].i : -1, mid=y+S/2, fin=E(t,12.9,13.4);
  text(g,"Qwen",xa+S/2,98,{size:34,weight:600,color:C.a,align:"center",alpha:seg(t,.1,.5)}); text(g,"Mistral",xb+S/2,98,{size:34,weight:600,color:C.b,align:"center",alpha:seg(t,2.3,2.7)});
  drawTable(g,TB().A,xa,y,S,C.a,i=>i,seg(t,.3,2),seg(t,.2,.5),hot); drawTable(g,TB().B,xb,y,S,C.b,pos,seg(t,2.4,3.8),seg(t,2.3,2.6),hot);
  const na = seg(t,4.4,4.9)*(1-seg(t,8.4,8.7)); text(g,Math.round(clamp(sim)*100)+"%",640,mid+14,{size:92,weight:700,align:"center",alpha:na}); text(g,"similar",640,mid+56,{size:30,color:C.mute,align:"center",alpha:na});
  if (hot>=0){ const u=(t-8.7)-hi*w, al=Math.min(seg(u,0,.2),1-seg(u,w-.18,w)), c=S/TB().n, yy=y+(hot+.5)*c, R=rows[hi]; g.save(); g.globalAlpha=al*.9; g.strokeStyle=C.a; g.lineWidth=2.5; g.beginPath(); g.moveTo(xa,yy); g.lineTo(xa+S,yy); g.stroke(); g.strokeStyle=C.b; g.beginPath(); g.moveTo(xb,yy); g.lineTo(xb+S,yy); g.stroke(); g.restore(); text(g,R.label,640,mid+16,{size:52,weight:700,align:"center",alpha:al}); text(g,R.a,640,mid-62,{size:28,weight:600,color:C.a,align:"center",alpha:al}); text(g,R.b,640,mid+78,{size:28,weight:600,color:C.b,align:"center",alpha:al}); }
  if (fin>0){ text(g,"✓",640,mid-8,{size:96,weight:700,align:"center",alpha:fin}); text(g,"proof checked in Lean",640,mid+48,{size:28,color:C.mute,align:"center",alpha:fin}); }
  caption(g,t,[[.2,"Which concepts light up together?"],[2.4,"In Mistral, it looks like noise."],[4.5,"Reorder it, and it’s the same picture."],[8.5,"The same concepts find each other."],[12.8,"And we prove when the answer is unique."]]);
}};

/* ================= 3. it works */
const clip3 = { id:"3_it_works", dur:13.5, poster:12.6, draw(g,t){ clear(g);
  const f = 1-seg(t,6.9,7.4), sz=52, xq=100;
  if (f>0){ g.save(); g.globalAlpha=f; const y1=236, y2=452, pre="The capital of ", wpre=measure(g,pre,sz), wF=measure(g,"France",sz,700), wG=measure(g,"Germany",sz,700), post=" is the city of ", go=E(t,2.5,4.1), hit=seg(t,4.1,4.4);
    text(g,"Qwen reads",xq,y1-66,{size:25,color:C.a,weight:600,alpha:seg(t,.1,.5)}); text(g,pre,xq,y1,{size:sz,alpha:seg(t,.2,.6)}); text(g,"France",xq+wpre,y1,{size:sz,weight:700,color:C.a,alpha:seg(t,.2,.6)*(1-.65*seg(t,2.5,2.9))}); text(g,post,xq+wpre+wF,y1,{size:sz,alpha:seg(t,.2,.6)});
    g.fillStyle=C.line; g.fillRect(xq,344,W-2*xq,2);
    text(g,"Mistral reads",xq,y2-66,{size:25,color:C.b,weight:600,alpha:seg(t,.9,1.3)}); text(g,pre,xq,y2,{size:sz,alpha:seg(t,1,1.4)}); text(g,"Germany",xq+wpre,y2,{size:sz,weight:700,color:C.b,alpha:seg(t,1,1.4)*(1-hit)}); const x3=xq+wpre+wG; text(g,post,x3,y2,{size:sz,alpha:seg(t,1,1.4)});
    const xa=x3+measure(g,post,sz), b=seg(t,1.7,2.1), ch=seg(t,5,5.35); text(g,"Berlin",xa,y2-ch*26,{size:sz,weight:700,alpha:b*(1-ch)}); text(g,"Paris",xa,y2+(1-out(ch))*26,{size:sz,weight:700,color:C.a,alpha:ch});
    if (ch>0){ g.globalAlpha=f*ch; g.fillStyle=C.a; g.fillRect(xa,y2+12,measure(g,"Paris",sz,700)*out(ch),4); g.globalAlpha=f; }
    if (go>0){ const x=xq+wpre+lerp(0,(wG-wF)/2,go), y=lerp(y1,y2,go)-Math.sin(go*Math.PI)*8, k=1+.08*Math.sin(go*Math.PI), pad=lerp(18,(wG-wF)/2-2,go), w=wF+2*pad; g.fillStyle=C.a; rr(g,x-pad,y-sz*.92,w,sz*1.3,12); g.fill(); text(g,"France",x,y,{size:sz,weight:700,color:"#1A1204"}); }
    g.restore(); }
  const u = t-7.2; if (u>0){ const M=D.ap.models, n=M.length, c=46, S=c*n, x0=190, y0=132, ord=D.apOrder; let done=0; M.forEach((m,i)=>{ text(g,m.s,x0-14,y0+i*c+c*.66,{size:19,color:C.mute,align:"right",alpha:seg(u,0,.5)}); g.save(); g.translate(x0+i*c+c*.66,y0-10); g.rotate(-Math.PI/2); text(g,m.s,0,0,{size:19,color:C.mute,alpha:seg(u,0,.5)}); g.restore(); }); text(g,"into →",x0-14,y0-36,{size:19,weight:700,color:C.b,align:"right",alpha:seg(u,0,.5)}); text(g,"from ↓",x0-14,y0-10,{size:19,weight:700,color:C.a,align:"right",alpha:seg(u,0,.5)});
    for (let k=0;k<90;k++){ const [i,j]=ord[k], a=seg(u,.3+k*.032,.3+k*.032+.28); g.globalAlpha=1; g.fillStyle=C.panel; rr(g,x0+j*c+2,y0+i*c+2,c-4,c-4,7); g.fill(); if (a>0){ const r=D.ap.r[M[i].k+">"+M[j].k]; if (r>=.7) done++; g.globalAlpha=a*(r>=.7?clamp(.5+(r-.9)*1.1,.45,1):.0); g.fillStyle=C.a; rr(g,x0+j*c+2,y0+i*c+2,c-4,c-4,7); g.fill(); } } g.globalAlpha=1;
    text(g,String(done),930,330,{size:150,weight:700,align:"center",alpha:seg(u,.2,.6)}); text(g,"of 90 model combinations",930,386,{size:34,color:C.ink,align:"center",alpha:seg(u,.2,.6)}); text(g,"10 LLMs from 7 labs",930,432,{size:27,color:C.mute,align:"center",alpha:seg(u,.2,.6)}); }
  caption(g,t,[[.2,"Two models, two questions."],[2.4,"Hand Mistral what Qwen thinks of as “France”."],[4.9,"Mistral changes its answer."],[7.2,"As good as using paired data."]]);
}};

/* ================= 4. two labs, one model */
const clip4 = { id:"4_hybrid", dur:15, poster:13.8, draw(g,t){ clear(g);
  const bw=250, bh=11, gap=3.6, base=600, nA=28, nB=32, cutA=9, cutB=11, j=E(t,3.6,5.2), xA=150, xB=lerp(470,150,j), fA=1-E(t,2.2,3.1), st=bh+gap;
  const y=(k)=>base-k*st; const shiftB = lerp(0,(cutB-cutA)*st,j); const wave=((t-6)*26)%((cutA+nB-cutB)+16);
  for (let k=0;k<nA;k++){ const keep=k<cutA; g.globalAlpha=seg(t,.1+k*.015,.4+k*.015)*(keep?1:fA); const lit = t>6 && keep ? clamp(1-Math.abs(wave-k)/3) : 0; g.fillStyle=mix(C.a,"#FFFFFF",lit*.75); rr(g,xA,y(k),bw,bh,3); g.fill(); }
  for (let k=0;k<nB;k++){ const keep=k>=cutB; g.globalAlpha=seg(t,.5+k*.015,.8+k*.015)*(keep?1:fA); const kk=k-cutB+cutA, lit=t>6 && keep ? clamp(1-Math.abs(wave-kk)/3) : 0; g.fillStyle=mix(C.b,"#FFFFFF",lit*.75); rr(g,xB,y(k)+shiftB,bw,bh,3); g.fill(); }
  g.globalAlpha=1; const lab=1-seg(t,3.3,3.8); text(g,"Qwen",xA+bw/2,646,{size:30,weight:700,color:C.a,align:"center",alpha:seg(t,.2,.6)}); text(g,"Mistral",470+bw/2,646,{size:30,weight:700,color:C.b,align:"center",alpha:seg(t,.6,1)*lab}); text(g,"Mistral",xA+bw/2,y(nB-cutB+cutA)-4+st,{size:30,weight:700,color:C.b,align:"center",alpha:seg(t,5,5.4)});
  const cutY=y(cutA-1)-gap/2; if (j>.9){ g.save(); g.globalAlpha=seg(t,5.1,5.5); g.strokeStyle=C.ink; g.lineWidth=2; g.beginPath(); g.moveTo(xA-28,cutY); g.lineTo(xA-8,cutY); g.stroke(); g.restore(); text(g,"rotation",xA-36,cutY+8,{size:24,color:C.mute,align:"right",alpha:seg(t,5.1,5.5)}); }
  const X=545, EX=D.hybridShow, per=4.4; EX.forEach((e,i)=>{ const u=t-6-i*per; if (u<0 || (u>per && i<EX.length-1)) return; const al=(i<EX.length-1)?1-seg(u,per-.3,per):1, full=e[0]+e[1], chars=Math.floor(e[0].length+Math.max(0,u-.9)*26), shown=full.slice(0,chars), L=wrap(g,full,650,58,600); let used=0; L.forEach((ln,q)=>{ const s=shown.slice(used,used+ln.length); const a=clamp(e[0].length-used,0,s.length); const p1=s.slice(0,a), p2=s.slice(a); const w1=text(g,p1,X,270+q*78,{size:58,weight:600,color:C.mute,alpha:al*seg(u,0,.4)}); text(g,p2,X+w1,270+q*78,{size:58,weight:600,color:C.ink,alpha:al}); used+=ln.length+1; }); });
  const cap=[[.2,"Two LLMs from two companies."],[2.2,"Keep the bottom of one, the top of the other."],[5.2,"Join them with one rotation. No training."],[10.4,"One half reads, the other writes."]]; caption(g,t,[...cap.map(([a,b])=>[a,b])],72,38);
}};

/* ================= 5. borrowed feature */
const clip5 = { id:"5_steer", dur:14, poster:8.6, draw(g,t){ clear(g);
  const chip=(x,y,s,lab,col,al=1,sc=1)=>{ g.save(); g.globalAlpha=al; g.translate(x,y); g.scale(sc,sc); const w=measure(g,lab,34,700)+104; g.fillStyle=C.panel; g.strokeStyle=col; g.lineWidth=3; rr(g,-w/2,-38,w,76,38); g.fill(); g.stroke(); text(g,s,-w/2+26,13,{size:38}); text(g,lab,-w/2+80,12,{size:34,weight:700,color:col}); g.restore(); };
  const go=E(t,4.2,5.4), sw=seg(t,9.6,10), one=1-sw;
  text(g,"Mistral",250,120,{size:34,weight:700,color:C.b,align:"center",alpha:seg(t,.1,.5)}); g.save(); g.globalAlpha=seg(t,.1,.5); g.fillStyle=C.panel; rr(g,90,150,320,430,24); g.fill(); g.fillStyle=C.panel2||"#1E212B"; rr(g,470,150,720,430,24); g.fill(); g.restore();
  const r=rng(5); for (let i=0;i<190;i++){ const x=118+r()*264, y=176+r()*378; g.globalAlpha=.3+.4*r(); g.globalAlpha*=seg(t,.3,.9); g.fillStyle=C.b; g.beginPath(); g.arc(x,y,3,0,6.29); g.fill(); } g.globalAlpha=1;
  const show=(X)=>{ text(g,X.model,830,120,{size:34,weight:700,color:C.a,align:"center",alpha:X.al}); text(g,X.prompt,510,226,{size:36,color:C.mute,alpha:X.al}); const on=X.on, body=on?X.after:X.before, n=Math.floor(Math.max(0,X.u)*30), L=wrap(g,body,650,on?54:44,on?700:500); let used=0; L.forEach((ln,q)=>{ text(g,body.slice(0,n).slice(used,used+ln.length),510,306+q*68,{size:on?54:44,weight:on?700:500,color:on?C.ink:C.soft||"#B9BBC6",alpha:X.al}); used+=ln.length+1; }); };
  if (one>0){ show({model:"Yi",prompt:"Here is what I know:",before:"f is a function from ℝ to ℝ.",after:"I am a tiger, a powerful and majestic creature.",on:t>5.4,u:t>5.4?t-5.5:t-2.2,al:one*seg(t,1.8,2.2)}); chip(lerp(250,1060,go),lerp(365,525,go)-Math.sin(go*Math.PI)*70,"🐯","tiger",mix(C.b,C.a,go),one*seg(t,.9,1.3),lerp(1,.86,go)); }
  if (sw>0){ const u=t-10; show({model:"Qwen",prompt:"Here is what I know:",before:"",after:"The probability of a hurricane hitting Florida in any given year is 1/10.",on:true,u:u-.5,al:sw}); const q=E(u,0,.7); chip(lerp(250,1040,q),lerp(365,525,q)-Math.sin(q*Math.PI)*70,"🌀","hurricane",mix(C.b,C.a,q),sw,lerp(1,.8,q)); }
  caption(g,t,[[.4,"A feature someone found inside Mistral."],[4,"Rotate it into another LLM…"],[5.6,"…and that LLM starts thinking it, too."],[10.2,"No pairs. No training."]],664,40);
}};
const CLIPS=[clip0,clip1,clip2,clip3,clip4,clip5];
if (typeof module!=="undefined") module.exports={CLIPS};
