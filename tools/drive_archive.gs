/**
 * Google Apps Script web app that stores every scan of the U-PIG backend in a Google Drive folder:
 * one sub-folder per scan with data.txt, result.json, screenshot.jpg and the brand logos.
 * The backend can also read a scan's folder back (GET ...?action=read), to show an old scan again in the web app.
 *
 * Set up once, signed in as the owner (or an editor) of the Drive folder:
 *   1. https://script.google.com  ->  New project  ->  replace the code with this file.
 *   2. Put your folder's id in FOLDER_ID (the part after /folders/ in its link) and a long random text in TOKEN.
 *   3. Deploy  ->  New deployment  ->  type "Web app"  ->  Execute as: Me  ->  Who has access: Anyone  ->  Deploy,
 *      and allow the Drive permission it asks for.
 *   4. Copy the web app URL (https://script.google.com/macros/s/.../exec) into the backend's .env:
 *        DRIVE_ARCHIVE_URL=<that URL>
 *        DRIVE_ARCHIVE_TOKEN=<the same TOKEN>
 *      and restart the backend.
 * After changing this code: Deploy -> Manage deployments -> edit -> Version: New version (the URL stays the same).
 */
const FOLDER_ID = 'PUT-YOUR-DRIVE-FOLDER-ID-HERE';
const TOKEN = 'CHANGE-ME-to-a-long-random-text';

const ALLOWED = { 'text/plain': true, 'image/jpeg': true, 'image/png': true, 'image/webp': true, 'image/gif': true };
const MAX_FILES = 8;
const MAX_READ_BYTES = 20 * 1024 * 1024;

function doPost(e) {
  try {
    const body = JSON.parse(e.postData.contents);
    if (TOKEN.indexOf('CHANGE-ME') === 0 || body.token !== TOKEN) return answer({ ok: false, error: 'bad token' });
    const name = clean(body.folder, 150) || 'scan';
    const files = (body.files || []).slice(0, MAX_FILES);
    const folder = DriveApp.getFolderById(FOLDER_ID).createFolder(name);
    files.forEach(function (file) {
      const mime = ALLOWED[file.mime] ? file.mime : 'text/plain';
      const fileName = clean(file.name, 80) || 'file';
      const blob = file.base64
        ? Utilities.newBlob(Utilities.base64Decode(file.base64), mime, fileName)
        : Utilities.newBlob(String(file.text || ''), mime, fileName);      // text is stored as UTF-8
      folder.createFile(blob);
    });
    return answer({ ok: true, folder_id: folder.getId(), folder_url: folder.getUrl(), files: files.length });
  } catch (error) {
    return answer({ ok: false, error: String(error).slice(0, 200) });
  }
}

/**
 * ?action=read&token=...&folder_id=...  gives back the files of one scan folder (base64).
 * Opening the URL without these in a browser only shows that the web app is deployed.
 */
function doGet(e) {
  try {
    const p = (e && e.parameter) || {};
    if (p.action !== 'read') return answer({ ok: true, service: 'upig-drive-archive', read: true });
    if (TOKEN.indexOf('CHANGE-ME') === 0 || p.token !== TOKEN) return answer({ ok: false, error: 'bad token' });
    const folder = DriveApp.getFolderById(String(p.folder_id || ''));
    let inside = false;                                   // only folders this script made in the archive folder
    const parents = folder.getParents();
    while (parents.hasNext()) if (parents.next().getId() === FOLDER_ID) inside = true;
    if (!inside) return answer({ ok: false, error: 'not a scan folder of this archive' });
    const files = [];
    let total = 0;
    const list = folder.getFiles();
    while (list.hasNext() && files.length < MAX_FILES) {
      const file = list.next();
      const size = file.getSize();
      if (total + size > MAX_READ_BYTES) continue;
      total += size;
      const blob = file.getBlob();
      files.push({ name: file.getName(), mime: blob.getContentType(), base64: Utilities.base64Encode(blob.getBytes()) });
    }
    return answer({ ok: true, files: files });
  } catch (error) {
    return answer({ ok: false, error: String(error).slice(0, 200) });
  }
}

function clean(value, limit) {
  return String(value || '').replace(/[\\/:*?"<>|\u0000-\u001f]/g, '_').slice(0, limit).trim();
}

function answer(data) {
  return ContentService.createTextOutput(JSON.stringify(data)).setMimeType(ContentService.MimeType.JSON);
}
