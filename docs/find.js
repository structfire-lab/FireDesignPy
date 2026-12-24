(() => {
  const data = window.manualSections, header = document.querySelector("header");
  if (!data || !header) return;
  const ko = document.documentElement.lang === "ko", word = (a,b) => ko ? a : b;
  const root = new URL("./", document.currentScript.src);
  const loc = new URL(location.href);
  const current = (ko?"ko/":"")+(loc.pathname.split("/").pop() || "index.html");
  const box = document.createElement("div");
  box.className = "manual-find";
  box.innerHTML = '<form role="search"><select></select><input type="search" maxlength="90" autocomplete="off"><button type="submit"></button><button type="button"></button><button type="button"></button><button type="button"></button><output aria-live="polite"></output></form><div class="matches" hidden></div>';
  header.after(box);
  const [form, list] = box.children;
  const [scope, input, search, prev, next, reset, status] = form.children;
  scope.setAttribute("aria-label",word("검색 범위","Search scope"));
  scope.add(new Option(word("한국어 매뉴얼","English manual"),"manual"));
  scope.add(new Option(word("현재 페이지","This page"),"page"));
  scope.add(new Option(word("한국어 + 영어","English + Korean"),"all"));
  input.placeholder=word("용어, 수식 기호, API 검색","Search terms, symbols, and APIs");
  input.setAttribute("aria-label",input.placeholder);
  search.textContent=word("검색","Search");prev.textContent=word("◀ 이전 절","◀ Previous section");
  next.textContent=word("다음 절 ▶","Next section ▶");reset.textContent=word("지우기","Clear");
  const param=loc.searchParams;
  if(["page","all"].includes(param.get("scope")))scope.value=param.get("scope");
  input.value=(param.get("q")||"").slice(0,90);
  let hits=[], active=-1, pattern;
  const aliases = new Map(["호장법","호장제어","호장","arclength","arclengthmethod","arclengthcontrol"].map(t=>[t,"arc-length"]));
  aliases.set("외력노름","환산 하중");aliases.set("변위노름","환산 변위");
  function clearHighlights(){
    document.querySelectorAll("mark[data-manual]").forEach(m=>m.replaceWith(document.createTextNode(m.textContent)));
    document.querySelector("article")?.normalize();
  }
  function paint(node, str, selected=false){
    let start=0;
    for (const m of str.matchAll(pattern)){
      const mark=document.createElement("mark");mark.dataset.manual="";mark.textContent=m[0];
      if(selected)mark.className="current-hit";
      node.append(str.slice(start,m.index),mark);start=m.index+m[0].length;
    }
    node.append(str.slice(start));
  }
  function highlight(anchor){
    clearHighlights();
    const article=document.querySelector("article"); if(!article)return;
    const walker=document.createTreeWalker(article,NodeFilter.SHOW_TEXT);
    const parts=[];let part="main";
    while(walker.nextNode()){
      const t=walker.currentNode,e=t.parentElement;
      if(e.closest('svg,script,style'))continue;
      const heading=e.closest("h2[id],h3[id],h4[id]");
      if(heading)part=heading.id;
      if(t.data.search(pattern)>=0)parts.push([t,part===anchor]);
    }
    for(const [t,selected] of parts){
      if(selected){const details=t.parentElement.closest("details");if(details)details.open=true}
      const f=document.createDocumentFragment();paint(f,t.data,selected);t.replaceWith(f);
    }
  }
  function href(i){
    const [path,id]=hits[i], url=new URL(path,root);
    url.searchParams.set("q",input.value.trim());
    url.searchParams.set("scope",scope.value);url.hash=id;return url.href;
  }
  function refresh(show){
    clearHighlights();list.replaceChildren();list.hidden=true;prev.disabled=next.disabled=true;
    active=-1;hits=[];status.textContent="";
    const raw=input.value.trim();if(!raw)return;
    const q=aliases.get(raw.toLowerCase().replace(/[\s-]/g,""))||raw;
    pattern=new RegExp(q.replace(/[.*+?^$()|[\]\\]/g,"\\$&").replace(/\s+/g,"\\s+"),"gi");
    for(const row of data){
      const [file,id,title,section,body]=row;
      if(scope.value==="manual" && file.startsWith("ko/")!==ko)continue;
      if(scope.value==="page" && file!==current)continue;
      const score=section.search(pattern)>=0?0:body.search(pattern)>=0?1:2;
      if(score!==2)hits.push([...row,score]);
    }
    hits.sort((a,b)=>a[5]-b[5]);
    active=hits.findIndex(r=>r[0]===current && "#"+r[1]===location.hash);
    prev.disabled=next.disabled=hits.length<2;
    status.textContent=(active>=0?(active+1)+" / ":"")+hits.length+word("개 절"," sections")+(raw!==q?" · "+q:"");
    if(!hits.length){
      const p=document.createElement("p");p.textContent=word("검색 결과가 없습니다. 검색 범위나 용어를 바꿔 보세요.","No results. Change the search scope or term.");list.append(p);
    }
    for(let i=0;i<hits.length;i++){
      const [file,id,title,section,body]=hits[i];
      const a=document.createElement("a");a.href=href(i);
      const j=body.search(pattern), begin=Math.max(0,j-36), snippet=document.createElement("span");
      const label=(scope.value==="all"?(file.startsWith("ko/")?"[KO] ":"[EN] "):"")+title+(title!==section?"  ›  "+section:"");
      paint(a,label);paint(snippet,(begin?"…":"")+body.slice(begin,begin+130)+(body.length>begin+130?"…":""));
      a.append(snippet);list.append(a);
    }
    list.hidden=!show;list.scrollTop=0;
    highlight(active>=0?hits[active][1]:"");
    if(!show && active>=0)requestAnimationFrame(()=>document.getElementById(hits[active]?.[1])?.scrollIntoView());
  }
  form.onsubmit=e=>{e.preventDefault();refresh(true)};
  input.oninput=()=>{if(!input.value)clear();else refresh(true)};
  scope.onchange=()=>refresh(true);
  prev.onclick=()=>location.assign(href(active<=0?hits.length-1:active-1));
  next.onclick=()=>location.assign(href((active+1)%hits.length));
  function clear(){
    input.value="";refresh(false);input.focus();
    const url=new URL(location.href);
    if(url.searchParams.has("q")){url.searchParams.delete("scope");url.searchParams.delete("q");try{history.replaceState(null,"",url)}catch{location.replace(url.href)}}
  }
  reset.onclick=clear;
  document.addEventListener("keydown",e=>{
    if(e.key==="Escape")list.hidden=true;
    if(e.key==="/"&&!e.ctrlKey&&!e.metaKey&&!/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)){e.preventDefault();input.focus();input.select()}
    if(e.key==="ArrowDown"&&e.target===input&&list.firstElementChild?.href){e.preventDefault();list.hidden=false;list.firstElementChild.focus()}
  });
  document.addEventListener("click",e=>{if(!box.contains(e.target))list.hidden=true});
  window.addEventListener("hashchange",()=>refresh(false));
  refresh(false);
})();
