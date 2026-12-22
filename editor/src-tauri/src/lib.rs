mod bridge;

type Progress = tauri::ipc::Channel<serde_json::Value>;

async fn run_with_progress(
    command: &'static str,
    payload: String,
    progress: Progress,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        bridge::invoke_stream(command, &payload, Some(progress))
    })
    .await
    .map_err(|error| format!("Robbie connection task failed: {error}"))?
}

async fn invoke_bridge(command: &str, payload: &str) -> Result<String, String> {
    let command = command.to_owned();
    let payload = payload.to_owned();
    tauri::async_runtime::spawn_blocking(move || bridge::invoke(&command, &payload))
        .await
        .map_err(|error| format!("Robbie connection task failed: {error}"))?
}

#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! Robbie Studio is online and connected.", name)
}

#[tauri::command]
async fn ask_robbie(prompt: String, progress: Progress) -> Result<String, String> {
    let payload = serde_json::json!({ "message": prompt }).to_string();
    run_with_progress("chat", payload, progress).await
}

#[tauri::command]
async fn get_system_telemetry() -> Result<String, String> {
    invoke_bridge("system", "{}").await
}

#[tauri::command]
async fn get_memory_profile() -> Result<String, String> {
    invoke_bridge("memory", "{}").await
}

#[tauri::command]
async fn get_backend_status() -> Result<String, String> {
    invoke_bridge("status", "{}").await
}

#[tauri::command]
async fn reset_chat() -> Result<String, String> {
    invoke_bridge("reset", "{}").await
}

#[tauri::command]
async fn manage_memory(
    action: Option<String>,
    key: Option<String>,
    value: Option<String>,
    title: Option<String>,
    content: Option<String>,
) -> Result<String, String> {
    let payload = serde_json::json!({
        "action": action.unwrap_or_else(|| "get".to_string()),
        "key": key,
        "value": value,
        "title": title,
        "content": content
    })
    .to_string();
    invoke_bridge("memory", &payload).await
}

#[tauri::command]
async fn run_research(
    topic: String,
    max_sources: Option<u32>,
    progress: Progress,
) -> Result<String, String> {
    let payload = serde_json::json!({ "topic": topic, "max_sources": max_sources }).to_string();
    run_with_progress("research", payload, progress).await
}

#[tauri::command(rename_all = "snake_case")]
#[allow(non_snake_case)]
async fn evaluate_patent(
    progress: Progress,
    title: Option<String>,
    description: Option<String>,
    workspace_path: Option<String>,
    workspacePath: Option<String>,
    domain: Option<String>,
    depth: Option<String>,
    auto_boost: Option<bool>,
    autoBoost: Option<bool>,
) -> Result<String, String> {
    let resolved_workspace = workspace_path.or(workspacePath);
    let resolved_auto_boost = auto_boost.or(autoBoost).unwrap_or(true);
    let payload = serde_json::json!({
        "action": "evaluate",
        "title": title,
        "description": description,
        "workspace_path": resolved_workspace,
        "domain": domain,
        "depth": depth.unwrap_or_else(|| "deep".to_string()),
        "auto_boost": resolved_auto_boost
    })
    .to_string();
    run_with_progress("patent", payload, progress).await
}

#[tauri::command(rename_all = "snake_case")]
#[allow(non_snake_case)]
async fn boost_patent(
    progress: Progress,
    feature_id: Option<String>,
    revision: Option<String>,
    dossier_id: Option<String>,
    dossierId: Option<String>,
) -> Result<String, String> {
    let resolved_id = dossier_id
        .or(dossierId)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Missing required argument: dossier_id".to_string())?;
    let payload = serde_json::json!({
        "action": "boost",
        "feature_id": feature_id,
        "revision": revision,
        "dossier_id": resolved_id
    })
    .to_string();
    run_with_progress("patent", payload, progress).await
}

#[tauri::command]
async fn list_patent_dossiers() -> Result<String, String> {
    invoke_bridge("patent", r#"{"action":"list"}"#).await
}

#[tauri::command(rename_all = "snake_case")]
#[allow(non_snake_case)]
async fn get_patent_dossier(
    dossier_id: Option<String>,
    dossierId: Option<String>,
) -> Result<String, String> {
    let resolved_id = dossier_id
        .or(dossierId)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Missing required argument: dossier_id".to_string())?;
    let payload = serde_json::json!({
        "action": "get",
        "dossier_id": resolved_id
    })
    .to_string();
    invoke_bridge("patent", &payload).await
}

#[tauri::command(rename_all = "snake_case")]
#[allow(non_snake_case)]
async fn delete_patent_dossier(
    dossier_id: Option<String>,
    dossierId: Option<String>,
) -> Result<String, String> {
    let resolved_id = dossier_id
        .or(dossierId)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Missing required argument: dossier_id".to_string())?;
    let payload = serde_json::json!({
        "action": "delete",
        "dossier_id": resolved_id
    })
    .to_string();
    invoke_bridge("patent", &payload).await
}

#[tauri::command]
async fn execute_code(code: String) -> Result<String, String> {
    let payload = serde_json::json!({ "code": code }).to_string();
    invoke_bridge("execute", &payload).await
}

#[tauri::command]
async fn launch_app(app: String) -> Result<String, String> {
    let payload = serde_json::json!({ "app": app }).to_string();
    invoke_bridge("launch", &payload).await
}

#[tauri::command]
#[allow(non_snake_case)]
async fn run_diagnostic(
    diag_type: Option<String>,
    diagType: Option<String>,
    query: Option<String>,
) -> Result<String, String> {
    let target = query
        .or(diagType)
        .or(diag_type)
        .unwrap_or_else(|| "all".to_string());
    let payload = serde_json::json!({
        "query": target,
        "type": target
    })
    .to_string();
    invoke_bridge("diagnose", &payload).await
}

#[tauri::command]
async fn browse_files(
    action: String,
    path: String,
    pattern: Option<String>,
) -> Result<String, String> {
    let payload = serde_json::json!({
        "action": action,
        "path": path,
        "pattern": pattern.unwrap_or_else(|| "*".to_string())
    })
    .to_string();
    invoke_bridge("files", &payload).await
}

#[tauri::command]
async fn read_project_file(file_path: String) -> Result<String, String> {
    let payload = serde_json::json!({"action": "read", "path": file_path}).to_string();
    let raw = invoke_bridge("files", &payload).await?;
    let result: serde_json::Value =
        serde_json::from_str(&raw).map_err(|error| error.to_string())?;
    result["content"]
        .as_str()
        .map(str::to_owned)
        .ok_or("The file could not be read".into())
}

#[tauri::command]
fn write_project_file(_file_path: String, _content: String) -> Result<bool, String> {
    Err("Safety Policy Enforced: Robbie operates under strict read-only computer safety. Modifying or writing files is disabled.".to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![
            greet,
            ask_robbie,
            get_system_telemetry,
            get_memory_profile,
            get_backend_status,
            reset_chat,
            manage_memory,
            run_research,
            evaluate_patent,
            boost_patent,
            list_patent_dossiers,
            get_patent_dossier,
            delete_patent_dossier,
            execute_code,
            launch_app,
            run_diagnostic,
            browse_files,
            read_project_file,
            write_project_file
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
