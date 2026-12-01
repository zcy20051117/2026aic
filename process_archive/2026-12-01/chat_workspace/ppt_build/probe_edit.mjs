import { PresentationFile, FileBlob } from '@oai/artifact-tool';
import fs from 'node:fs/promises';
const path='C:/Users/张晨昱/.codex/.chatgpt-projects/g-p-6aa0c4a84b048191be61ed38714553c8/output/航拍语义分割_DINOv3方案汇报.pptx';
const p=await PresentationFile.importPptx(await FileBlob.load(path));
console.log((await p.inspect({kind:'slide',maxChars:4000})).ndjson);
console.log(p.help('slide.shapes',{include:['notes','examples','index'],maxChars:5000}).text);
console.log('collection methods',Object.getOwnPropertyNames(Object.getPrototypeOf(p.slides.items[1].shapes)));
console.log('shape methods',Object.getOwnPropertyNames(Object.getPrototypeOf(p.slides.items[1].shapes.items[0])));
await fs.writeFile('ppt_build/imported.json',JSON.stringify(p.toProto()));
