import { build } from "esbuild"
import {mkdir,copyFile,access} from "node:fs/promises"
await mkdir('dist',{recursive:true})
await build({entryPoints:['web/app.js'],outfile:'dist/arena.js',bundle:true,minify:true,target:'es2021',format:'iife'})
for(const file of ['index.html','style.css']) await copyFile('web/'+file,'dist/'+file)
for(const [name,weight] of [['oxanium',800],['rajdhani',700]]){
  const dir='node_modules/@fontsource/'+name
  await copyFile(dir+'/files/'+name+'-latin-'+weight+'-normal.woff2','dist/'+name+'.woff2')
  await copyFile(dir+'/LICENSE','dist/'+name+'-LICENSE.txt')
}
await copyFile('node_modules/three/LICENSE','dist/three-LICENSE.txt')
