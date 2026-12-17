/* Compile the committed TS/TSX in memory. All artifacts stay in the research checkout. */
const fs = require('node:fs'), path = require('node:path'), os = require('node:os');
const {execFileSync} = require('node:child_process'), {createRequire, Module} = require('node:module');
const platform = process.argv[2] || path.join(os.homedir(), 'Projects/bitmanager-platform');
const rev = '21e6de6be58c4aac9f5a2f6143f48958325c90df';
const req = createRequire(path.join(platform,'web/package.json'));
const ts=req('typescript'), React=req('react'), {renderToStaticMarkup}=req('react-dom/server');
const modules = new Map(), stubs = {
  '@/components/shared/Hint': {Tip: ({children}) => children},
  '@/lib/i18n': {LOCALE_COPY:{ru:{journal:{audio:{seekTurn:t=>t,replyPause: t=>t}},localeTag:'ru'}}},
  '@/store':{uiOverlaysStore:{locale:{get:()=> 'ru'}}},
  '@legendapp/state/react':{useSelector:f=>f()},
  'lucide-react':{Headphones:()=>null}
};
function load(filename) {
  if(modules.has(filename)) return modules.get(filename);
  const target='web/src/'+filename;
  const source=execFileSync('git',['-C',platform,'show',rev+':'+target],{encoding:'utf8'});
  const js=ts.transpileModule(source,{fileName:filename,compilerOptions:{jsx:ts.JsxEmit.ReactJSX,module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText;
  const m=new Module(target);m.require=id=>Object.hasOwn(stubs,id)?stubs[id]:id.startsWith('@/')?load(id.slice(2)+'.ts'):req(id);
  m._compile(js,target);modules.set(filename,m.exports);return m.exports;
}
const {speechPhrases}=load('lib/speechPhrases.ts');
const {transcriptTurns}=load('lib/journalTranscript.ts');
const {JournalTranscript}=load('components/journal/JournalTranscript.tsx');
const files = {}, hash = text => require('node:crypto').createHash('sha256').update(text).digest('hex');
function content(file){const bytes=fs.readFileSync(file); files[file.replace(os.homedir(), '~')]=hash(bytes);return bytes.toString('utf8');}
function parse(s){return content(s).trim().split('\n').map(l=>JSON.parse(l));}
function must(x,reason){if(!x)throw Error(reason);}
const dialogs=parse(path.join(__dirname,'../long-replies/dialogs.jsonl'));
const keys=new Map(parse(path.join(__dirname,'../long-replies/key.jsonl')).map(x=>[x.id,x]));
const audit=[];
for(const r of dialogs){
  const key=keys.get(r.id),parts=speechPhrases(r.reply);
  must(JSON.stringify(parts)===JSON.stringify(r.sentences),'unexpected ICU boundaries');
  const turns=transcriptTurns([{role:'agent',text:r.reply}]);
  const html=renderToStaticMarkup(React.createElement(JournalTranscript,{turns}));
  const bubbles=[...html.matchAll(/data-testid="journal-message"[^>]*>([^<]*)<\/div>/g)].map(x=>x[1]);
  must(JSON.stringify(bubbles)===JSON.stringify(parts),'rendered bubble contents disagree');
  const withTime=renderToStaticMarkup(React.createElement(JournalTranscript,{turns:[{...turns[0],at:3}],onSeek:()=>{}}));
  must((withTime.match(/data-testid="journal-turn-seek-/g)||[]).length===1,'seek per turn');
  const client=renderToStaticMarkup(React.createElement(JournalTranscript,{turns:[{role:'client',text:r.reply}]}));
  must((client.match(/data-testid="journal-message"/g)||[]).length===1,'client should have one bubble');
  audit.push({id:r.id,group:key.group,bubbles:bubbles.length,anchor_bubble:r.anchor_index+1,witness_bubble:key.witness_index+1,
              bubbles_between:Math.max(0,key.witness_index-r.anchor_index-1)});
}
const sites=path.join(os.homedir(),'bm-work/sites');
const batches = {};
batches['informer-grounding/native']=parse(path.join(sites,'admissibility-informer-grounding-20261203/model/native.jsonl'))
  .filter(r=>r.mode==='native').map(r=>[r.id,r.raw.choices[0].message.content||'']);
const fix=parse(path.join(sites,'admissibility-informer-repair-20261203/model/review-input.jsonl'));
for(const arm of ['base','generic','quoted'])batches['informer-repair/'+arm]=fix.filter(r=>r.arm===arm).map(r=>[r.id,r.public||'']);
for(const branch of ['lead-binding','consult-booking']){
  const dir=path.join(sites,'admissibility-'+branch+'-20261203/model');
  const rr=new Map(parse(path.join(dir,'native.jsonl')).filter(r=>r.mode==='native').map(r=>[r.id,r.raw.choices[0].message.content||'']));
  const aa=JSON.parse(content(path.join(dir,'aliases.json'))).filter(r=>r.mode==='native' && r.split==='test');
  batches[branch+'/test']=aa.map(r=>[r.id,rr.get(r.key)]);
}
const archive={};
for(const [arm,values] of Object.entries(batches)){
 const nonempty=values.filter(x=>x[1].trim()), hist={}, cases=[];
 for(const [id,text] of nonempty){
  const parts=speechPhrases(text);hist[parts.length]=(hist[parts.length]||0)+1;
  if(parts.length>=3)cases.push({id,phrases:parts});
 }
 archive[arm]={n:values.length,nonempty:nonempty.length,unique:new Set(nonempty.map(x=>x[1].trim())).size,hist,long:cases};
}
fs.writeFileSync(path.join(__dirname,'verification.json'),JSON.stringify({platform:rev,node:process.version,icu:process.versions.icu,react:React.version,typescript:ts.version,files,audit,archive},null,2)+'\n');
for(const [k,v] of Object.entries(archive))console.log(k,v.n,v.nonempty,v.hist,new Set(v.long.map(x=>x.phrases.join(' '))).size);
