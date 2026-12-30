mod engine;
mod model;
use axum::{body::{Body,Bytes}, extract::{DefaultBodyLimit,Request,State}, http::{header,HeaderValue,StatusCode}, middleware::{self,Next}, response::{IntoResponse,Response}, routing::{get,post}, Json,Router};
use clap::Parser;
use engine::{Engine,Message,Options,PERSONA};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{net::SocketAddr,path::PathBuf,sync::{atomic::{AtomicBool,Ordering},Arc,Mutex},time::{SystemTime,UNIX_EPOCH}};
use tokio::sync::{mpsc,Semaphore};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Parser)]
#[command(version,about="The Quarterdeck — a local pirate companion of 1720")]
struct Args {
    /// Local folder with model.safetensors, config.json and tokenizer.json.
    #[arg(long)] model_dir: Option<PathBuf>,
    #[arg(long,default_value="pirate")] name: String,
    #[arg(long,default_value_t=11435)] port: u16,
    /// CPU context/memory ceiling. Actual model context can be smaller.
    #[arg(long,default_value_t=2048)] context: usize,
    #[arg(long,default_value_t=2,value_parser=clap::value_parser!(u8).range(1..=2))] threads: u8,
    /// Numerical verification only: JSON array of token-ID arrays. No server.
    #[arg(long)] check_logits: Option<PathBuf>,
}
#[derive(Clone)]
struct App {
    engine: Arc<Mutex<Option<Engine>>>, name: String, port: u16,
    slot: Arc<Semaphore>, shutdown: Arc<AtomicBool>, context: usize, loaded: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    model: String, messages: Vec<Message>,
    #[serde(default="stream_default")] stream: bool,
    #[serde(default)] options: Options,
    #[serde(default)] format: Value,
    #[serde(default)] keep_alive: Option<Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateRequest {
    model: String, prompt: String,
    #[serde(default)] system: Option<String>,
    #[serde(default="stream_default")] stream: bool,
    #[serde(default)] options: Options,
    #[serde(default)] format: Value,
    #[serde(default)] raw: bool,
    #[serde(default)] keep_alive: Option<Value>,
}
fn stream_default()->bool{true}
fn error(status:StatusCode,text:impl ToString)->Response{(status,Json(json!({"error":text.to_string()}))).into_response()}
fn timestamp()->String {
    // Ollama consumers require an ISO8601 UTC timestamp. Implement civil-date
    // conversion here to keep this small server independent of a time library.
    let seconds=SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let days=(seconds/86400) as i64;let z=days+719468;let era=if z>=0 {z} else {z-146096}/146097;
    let doe=z-era*146097;let yoe=(doe-doe/1460+doe/36524-doe/146096)/365;let mut y=yoe+era*400;
    let doy=doe-(365*yoe+yoe/4-yoe/100);let mp=(5*doy+2)/153;let d=doy-(153*mp+2)/5+1;let m=mp+if mp<10 {3}else{-9};y+=if m<=2 {1}else{0};
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",seconds%86400/3600,seconds%3600/60,seconds%60)
}
async fn security(State(app):State<App>,request:Request,next:Next)->Response {
    let host=request.headers().get(header::HOST).and_then(|v|v.to_str().ok()).unwrap_or("");
    let a=format!("127.0.0.1:{}",app.port);let b=format!("localhost:{}",app.port);
    if host!=a && host!=b {return error(StatusCode::FORBIDDEN,"unrecognized loopback Host");}
    if let Some(origin)=request.headers().get(header::ORIGIN) {
        let origin=origin.to_str().unwrap_or("");
        if origin!=format!("http://{a}") && origin!=format!("http://{b}") {return error(StatusCode::FORBIDDEN,"cross-origin access is disabled");}
    }
    let mut response=next.run(request).await;
    let headers=response.headers_mut();
    headers.insert("x-content-type-options",HeaderValue::from_static("nosniff"));
    headers.insert("referrer-policy",HeaderValue::from_static("no-referrer"));
    headers.insert("cache-control",HeaderValue::from_static("no-store"));
    headers.insert("content-security-policy",HeaderValue::from_static("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"));
    response
}
async fn tags(State(app):State<App>)->Response {
    Json(json!({"models":if app.loaded{vec![json!({"name":app.name,"model":app.name,"modified_at":"2026-12-30T00:00:00Z","size":0,"digest":"local-user-supplied","details":{"format":"safetensors","family":"pirate","families":["pirate"],"parameter_size":"user-supplied","quantization_level":"F32"}})]}else{vec![]}})).into_response()
}
async fn health(State(app):State<App>)->Response {
    Json(json!({"status":"ok","model_loaded":app.loaded,"model":app.name,"context_cap":app.context,"local_only":true})).into_response()
}
async fn chat(State(app):State<App>,Json(request):Json<ChatRequest>)->Response {
    let _=request.keep_alive;
    generate(app,request.model,request.messages,None,request.options,request.format,request.stream,true).await
}
async fn generate_api(State(app):State<App>,Json(request):Json<GenerateRequest>)->Response {
    let _=request.keep_alive;
    let messages=vec![Message{role:"system".into(),content:request.system.unwrap_or_else(||PERSONA.into())},Message{role:"user".into(),content:request.prompt.clone()}];
    let raw=if request.raw {Some(request.prompt)}else{None};
    generate(app,request.model,messages,raw,request.options,request.format,request.stream,false).await
}
async fn generate(app:App,name:String,messages:Vec<Message>,raw:Option<String>,options:Options,format:Value,stream:bool,chat:bool)->Response {
    if name!=app.name && name!=format!("{}:latest",app.name) {return error(StatusCode::NOT_FOUND,"unknown model");}
    if messages.len()>100 || messages.iter().any(|m|m.content.len()>96000 || !["system","user","assistant","pirate"].contains(&m.role.as_str())) {return error(StatusCode::BAD_REQUEST,"invalid conversation or message limit exceeded");}
    if let Err(e)=options.validate(){return error(StatusCode::BAD_REQUEST,e);}
    if format.to_string().len()>65536{return error(StatusCode::BAD_REQUEST,"schema exceeds size limit");}
    if !app.loaded{return error(StatusCode::SERVICE_UNAVAILABLE,"no Pirate model loaded; start with --model-dir pointing to authorized local weights");}
    let permit=match app.slot.clone().try_acquire_owned(){Ok(p)=>p,Err(_)=>return error(StatusCode::TOO_MANY_REQUESTS,"the Captain is answering another conversation; try again shortly")};
    let (tx,mut rx)=mpsc::channel::<Value>(16);
    let model_name=app.name.clone();
    tokio::task::spawn_blocking(move||{
        let _permit=permit;
        let result=(||->anyhow::Result<_>{
            let mut state=app.engine.lock().map_err(|_|anyhow::anyhow!("model state unavailable"))?;
            let engine=state.as_mut().ok_or_else(||anyhow::anyhow!("model not loaded"))?;
            engine.generate(&messages,raw.as_deref(),&options,&format,|chunk|{
                if !stream {return Ok(());}
                let mut packet=json!({"model":model_name,"created_at":timestamp(),"done":false});
                if chat {packet["message"]=json!({"role":"assistant","content":chunk});}else{packet["response"]=json!(chunk);}
                tx.blocking_send(packet).map_err(|_|anyhow::anyhow!("request disconnected"))?;Ok(())
            },||tx.is_closed()||app.shutdown.load(Ordering::Relaxed))
        })();
        match result {
            Ok(g)=>{
                let mut packet=json!({"model":model_name,"created_at":timestamp(),"done":true,"done_reason":g.reason,"total_duration":g.nanos,"eval_duration":g.nanos,"eval_count":g.tokens,"prompt_eval_count":g.prompt_tokens});
                let content=if stream {""}else{&g.text};
                if chat {packet["message"]=json!({"role":"assistant","content":content});}else{packet["response"]=json!(content);}
                let _=tx.blocking_send(packet);
            }
            Err(e)=>{let _=tx.blocking_send(json!({"error":e.to_string()}));}
        }
    });
    if stream {
        use tokio_stream::StreamExt;
        let stream=ReceiverStream::new(rx).map(|packet|Ok::<Bytes,std::io::Error>(Bytes::from(format!("{}\n",packet))));
        ([(header::CONTENT_TYPE,"application/x-ndjson")],Body::from_stream(stream)).into_response()
    }else{
        match rx.recv().await {
            Some(packet) if packet.get("error").is_some()=>error(StatusCode::UNPROCESSABLE_ENTITY,packet["error"].as_str().unwrap_or("generation failed")),
            Some(packet)=>Json(packet).into_response(),
            None=>error(StatusCode::INTERNAL_SERVER_ERROR,"generation worker ended without a result"),
        }
    }
}
fn asset(mime:&'static str,content:&'static str)->impl IntoResponse {([(header::CONTENT_TYPE,mime)],content)}
#[tokio::main(worker_threads=2)]
async fn main()->anyhow::Result<()> {
    let args=Args::parse();
    anyhow::ensure!(args.port>0 && args.context>1 && args.context<=8192,"invalid port or context limit");
    anyhow::ensure!(!args.name.is_empty() && args.name.len()<=64 && args.name.chars().all(|c|c.is_ascii_alphanumeric()||"-_.".contains(c)),"invalid model name");
    std::env::set_var("RAYON_NUM_THREADS",args.threads.to_string());std::env::set_var("OMP_NUM_THREADS",args.threads.to_string());
    if let Some(input) = args.check_logits {
        let folder = args.model_dir.as_ref().ok_or_else(||anyhow::anyhow!("--check-logits requires --model-dir"))?;
        let sequences: Vec<Vec<u32>> = serde_json::from_slice(&std::fs::read(input)?)?;
        anyhow::ensure!(!sequences.is_empty() && sequences.len()<=32,"invalid verification input count");
        let mut model = model::Model::load(folder,args.context)?;
        let mut result=Vec::new();
        for tokens in sequences {
            model.reset();let full=model.step(&tokens)?;
            model.reset();let mut incremental=Vec::new();for token in &tokens {incremental=model.step(&[*token])?;}
            model.reset();let mut chunked=Vec::new();for chunk in tokens.chunks(3) {chunked=model.step(chunk)?;}
            result.push(json!({"full":full,"incremental":incremental,"chunked":chunked}));
        }
        println!("{}",serde_json::to_string(&result)?);return Ok(());
    }
    let engine=match args.model_dir {Some(path)=>Some(Engine::load(&path,args.context)?),None=>None};
    let loaded=engine.is_some();
    let app=App{engine:Arc::new(Mutex::new(engine)),name:args.name,port:args.port,slot:Arc::new(Semaphore::new(1)),shutdown:Arc::new(AtomicBool::new(false)),context:args.context,loaded};
    let router=Router::new()
        .route("/",get(||async{asset("text/html; charset=utf-8",include_str!("../../ui/index.html"))}))
        .route("/style.css",get(||async{asset("text/css; charset=utf-8",include_str!("../../ui/style.css"))}))
        .route("/app.js",get(||async{asset("text/javascript; charset=utf-8",include_str!("../../ui/app.js"))}))
        .route("/mark.svg",get(||async{asset("image/svg+xml",include_str!("../../ui/mark.svg"))}))
        .route("/chart.svg",get(||async{asset("image/svg+xml",include_str!("../../ui/chart.svg"))}))
        .route("/ship.svg",get(||async{asset("image/svg+xml",include_str!("../../ui/ship.svg"))}))
        .route("/api/tags",get(tags)).route("/api/version",get(||async{Json(json!({"version":"0.1.0"}))}))
        .route("/health",get(health)).route("/api/chat",post(chat)).route("/api/generate",post(generate_api))
        .fallback(||async{error(StatusCode::NOT_FOUND,"not found")})
        .layer(DefaultBodyLimit::max(256*1024)).layer(middleware::from_fn_with_state(app.clone(),security)).with_state(app.clone());
    let address=SocketAddr::from(([127,0,0,1],args.port));
    let listener=tokio::net::TcpListener::bind(address).await?;
    println!("The Quarterdeck: http://{address} — Ctrl+C to close");
    axum::serve(listener,router).with_graceful_shutdown(async move{let _=tokio::signal::ctrl_c().await;app.shutdown.store(true,Ordering::Relaxed);}).await?;
    Ok(())
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn timestamp_is_utc(){let t=timestamp();assert_eq!(t.len(),20);assert!(t.ends_with('Z'));assert_eq!(&t[10..11],"T");}
    #[test]fn request_rejects_unsupported_fields(){assert!(serde_json::from_value::<ChatRequest>(json!({"model":"pirate","messages":[],"tools":[]})).is_err());}
}
