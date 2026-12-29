const field=document.querySelector('#query'), box=document.querySelector('#results');
field.addEventListener('input',()=>{
 const term=field.value.trim().toLowerCase();
 box.replaceChildren();
 if(!term)return;
 for(const row of topics[document.documentElement.lang]){
   if(!row.text.toLowerCase().includes(term)) continue;
   const a=document.createElement('a');
   a.href=row.href; a.textContent=row.title; box.append(a);
 }
 if(!box.childElementCount)box.textContent=field.dataset.none;
});
