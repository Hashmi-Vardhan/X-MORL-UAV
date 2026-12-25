// Run from repository root. The same canvas code powers video and interactive playback.
const {createCanvas}=require('@napi-rs/canvas');
const fs=require('node:fs'),vm=require('node:vm'),{spawn}=require('node:child_process');
const canvas=createCanvas(1440,900);
const html=fs.readFileSync('media/Flight-Lab.html','utf8');
const context={document:{querySelector:()=>canvas}};
const code=html.split('<script>')[1].split('const len=')[0];
vm.runInNewContext(code+';this.render=draw;',context);
function shot(s){
 if(s<5)return [0,s,'Same city, two outcomes. Watch the first climb above the roofline.'];
 if(s<8)return [0,5.15,'At 5.0 s, the guard takes over. All 32 input subsets yield the same backup velocity.'];
 if(s<23)return [0,Math.min(5.15+(s-8)*1.2,20.5),'The guard releases after one step. The policy resumes the flight.'];
 if(s<28)return [1,s-23,'The same route and wind field, now with training seed 47.'];
 if(s<35)return [1,Math.min(39,5+(s-28)*6),'Both options are blocked. The drone holds for 68 decisions.   /   6× speed'];
 return [1,39,'The only city timeout in 600 flights. Safety alone cannot guarantee arrival.'];
}
async function movie(){
 context.render(...shot(12));
 fs.writeFileSync('media/flight.png',canvas.toBuffer('image/png'));
 if(process.argv.includes('--preview'))return;
 const ff=spawn('ffmpeg',['-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-video_size','1440x900','-framerate','24','-i','pipe:0','-an','-c:v','libx264','-threads','3','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart','media/X-MORL-Flight.mp4'],{stdio:['pipe','inherit','inherit']});
 ff.on('close',n=>{process.exitCode=n});
 for(let i=0;i<39*24;i++){
  context.render(...shot(i/24));
  if(!ff.stdin.write(Buffer.from(canvas.data())))await new Promise(done=>ff.stdin.once('drain',done));
 }
 ff.stdin.end();
}
movie();
