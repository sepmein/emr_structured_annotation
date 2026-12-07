// Check the authored local report; no clinical text is read or exported.
const {chromium}=require('C:/Users/Spencer/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs'),path=require('path');
const root=process.argv[2],url=process.argv[3];
if(!root||!/^http:\/\/127\.0\.0\.1:\d+\//.test(url))throw Error('Supply delivery directory and local report URL');
(async()=>{
 const snapshot=JSON.parse(fs.readFileSync(path.join(root,'report_app/src/data.json'),'utf8'));
 const browser=await chromium.launch({headless:true,executablePath:'C:/Users/Spencer/AppData/Local/ms-playwright/chromium-1223/chrome-win64/chrome.exe'});
 const checks={},errors=[];
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000}});page.setDefaultTimeout(10000);
  page.on('pageerror',e=>errors.push(e.message));await page.goto(url,{waitUntil:'networkidle'});
  await page.locator('.effectiveness-report').waitFor();
  if(await page.locator('h1[data-data-app-title]').innerText()!==snapshot.title)throw Error('Title mismatch');
  for(const section of snapshot.report.sections)if(await page.locator(`[data-component-id="${section.id}"]`).count()!==1)throw Error('Section missing: '+section.id);
  const chartIds=['label-support-chart','entity-chart','labels-heatmap','error-chart','category-chart','attribute-chart',
                  'detection-chart','case-chart','confusion-chart','speed-chart','speed-groups-chart','annotation-chart',
                  'training-loss-chart','validation-chart'];
  for(const id of chartIds){
   const card=page.locator(`[data-component-id="${id}"]`);await card.scrollIntoViewIfNeeded();
   const svg=card.locator('svg').first();const size=await svg.boundingBox();
   if(!size||size.width<50||size.height<50)throw Error('Chart has no visible area: '+id);
   const bars=await card.locator('.recharts-rectangle').count();
   const symbols=await card.locator('.recharts-scatter-symbol').count();
   const lines=await card.locator('.recharts-line-curve').count();
   if(bars+symbols+lines===0)throw Error('No painted marks: '+id);
   checks[id]={bars,symbols,lines,width:size.width,height:size.height};
   await card.screenshot({path:path.join(root,id+'.png')});
  }
  if(checks['entity-chart'].bars!==15||checks['speed-chart'].symbols!==182||checks['confusion-chart'].symbols!==16)throw Error('Dataset coverage does not match marks');
  const entity=page.locator('[data-component-id="entity-chart"]');
  const barSizes=await entity.locator('.recharts-bar').evaluateAll(groups=>groups.map(g=>[...g.querySelectorAll('path.recharts-rectangle')].map(p=>Number(p.getAttribute('height')))));
  for(const [i,key]of ['precision','recall','f1'].entries()){
   const values=snapshot.queries.overall.rows.map(r=>r[key]);const max=Math.max(...values),paint=Math.max(...barSizes[i]);
   if(values.some((v,j)=>Math.abs(v/max-barSizes[i][j]/paint)>1e-3))throw Error('Bar lengths disagree with evidence: '+key);
  }
  checks.entityRelativeScales=true;
  const heat=page.locator('[data-component-id="labels-heatmap"]');
  if(!(await heat.innerText()).includes('71.2%'))throw Error('F1 heatmap values absent');
  await heat.getByRole('button',{name:'实体范围',exact:true}).click();await page.locator('.menu-item-label').getByText('全部49类',{exact:true}).click();
  await page.waitForTimeout(150);
  const full=await heat.locator('.recharts-scatter-symbol').count();
  if(full!==147)throw Error('Expected full 49 x 3 matrix, got '+full);
  if((await heat.innerText()).split('—').length-1!==51)throw Error('17 unsupported classes must retain 51 null cells');
  await heat.screenshot({path:path.join(root,'labels_heatmap_all.png')});
  await heat.getByRole('button',{name:'实体范围',exact:true}).click();await page.locator('.menu-item-label').getByText('有参考32类',{exact:true}).click();
  if(await heat.locator('.recharts-scatter-symbol').count()!==96)throw Error('Supported-label view mismatch');
  await heat.getByRole('button',{name:'实体范围',exact:true}).click();await page.locator('.menu-item-label').getByText('重点12类',{exact:true}).click();
  if(await heat.locator('.recharts-scatter-symbol').count()!==36)throw Error('Label view reset failed');
  checks.labelScopeTransitions=true;
  const confusion=page.locator('[data-component-id="confusion-chart"]');
  await confusion.getByRole('button',{name:'显示',exact:true}).click();await page.locator('.menu-item-label').getByText('比例',{exact:true}).click();
  if(!(await confusion.innerText()).includes('84.6%'))throw Error('Row-normalized confusion value mismatch');
  await confusion.getByRole('button',{name:'显示',exact:true}).click();await page.locator('.menu-item-label').getByText('数量',{exact:true}).click();
  if(await confusion.locator('.recharts-scatter-symbol').count()!==16)throw Error('Confusion reset failed');
  checks.confusionNormalizationAndReset=true;
  const detection=page.locator('[data-component-id="detection-table"]');
  await detection.getByPlaceholder('Search data').fill('阳性');
  if(await detection.locator('tbody tr').count()!==1||!(await detection.innerText()).includes('100.00%'))throw Error('Attribute search mismatch');
  await detection.getByPlaceholder('Search data').fill('');checks.attributeSearchReset=true;
  const labels=page.locator('[data-component-id="labels-table"]');
  await labels.getByPlaceholder('Search data').fill('时间表达');
  if(await labels.locator('tbody tr').count()!==1||!(await labels.innerText()).includes('71.19%'))throw Error('Label table mismatch');
  await labels.getByPlaceholder('Search data').fill('');checks.labelSearchReset=true;
  await entity.scrollIntoViewIfNeeded();await entity.getByRole('button',{name:'同一人工参考上的实体精确率、召回率与F1 actions',exact:true}).click();
  await page.getByRole('menuitem',{name:'View data source',exact:true}).click();
  await page.waitForFunction(()=>document.body.innerText.includes('2TP/(2TP+FP+FN)'));
  await page.locator('button[aria-label="Close data source"]:visible').last().click();checks.sourceInspection=true;
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Desktop horizontal overflow');
  await page.evaluate(()=>scrollTo(0,0));await page.screenshot({path:path.join(root,'report_desktop.png')});
  await page.setViewportSize({width:390,height:844});await page.reload({waitUntil:'networkidle'});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Mobile horizontal overflow');
  for(const id of chartIds){const card=page.locator(`[data-component-id="${id}"]`);await card.scrollIntoViewIfNeeded();
   const box=await card.locator('svg').first().boundingBox();if(!box||box.width<40)throw Error('Mobile chart missing: '+id);
   if(['entity-chart','labels-heatmap','confusion-chart','speed-chart'].includes(id))await card.screenshot({path:path.join(root,id+'_mobile.png')});}
  await page.evaluate(()=>scrollTo(0,0));await page.screenshot({path:path.join(root,'report_mobile.png')});
  if(errors.length)throw Error('Runtime errors: '+errors.join(';'));
  fs.writeFileSync(path.join(root,'report_render_check.json'),JSON.stringify({status:'passed',url,artifactId:snapshot.id,
    buildStatus:snapshot.buildStatus,components:await page.locator('[data-component-id]').count(),desktopWidth:1440,mobileWidth:390,
    checks,consoleErrors:errors,notPerformed:['Medical acceptance','Model or HTTP load rerun','Publication']},null,2));
  console.log(JSON.stringify({status:'passed',charts:chartIds.length,checks:checks}));
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
