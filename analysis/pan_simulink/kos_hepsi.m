% KOS_HEPSI  Bolum 5.3'un butun kosulari (MATLAB R2026a).
cd(fileparts(mfilename('fullpath')));  close all;
if exist('kosu_kaydi.txt','file'), delete('kosu_kaydi.txt'); end
diary kosu_kaydi.txt
try
    fprintf('Baslangic %s, MATLAB %s\n', char(datetime('now')), version);
    fprintf('\n===== A) Tekrar uretim denetimi: J_L = 3,0e-4 (ara rapor degeri) =====\n');
    S_eski = pan_analiz(3.0e-4, 'denetim_JL300');  close all;
    fprintf('\n===== B) Yeni deger: J_L = 2,98e-4 =====\n');
    S_yeni = pan_analiz(2.98e-4, 'sekiller');      close all;
    fprintf('\n===== C) Hizlanma suresi =====\n');
    H = pan_hizlanma('sekiller');                  close all;
    fprintf('\n===== D) Gurultu sacilmasi =====\n');
    D = pan_sacilma();
    save('sonuclar_JL298.mat','S_eski','S_yeni','H','D');
    fprintf('\nBITTI %s\n', char(datetime('now')));
catch ME
    fprintf('\nHATA: %s\n', getReport(ME,'extended','hyperlinks','off'));
end
diary off
