function pan_model_olustur()
% PAN_MODEL_OLUSTUR  pan_ekseni.slx modelini komut satirindan sifirdan kurar.
%   Gereken: MATLAB + Simulink R2020a veya ustu (UTF-8 .m dosyasi, autorouting).
%   Toolbox gerekmez (Control System / DSP kullanilmadi).
%
%   Model ust duzeyi:
%     Hedef -> Kamera ve Dis Dongu (60 Hz) -> Ic Dongu (1 kHz) -> Mekanik -> Enkoder
%   Parametreler 'P' degiskeninden okunur (pan_parametreler.m).

mdl = 'pan_ekseni';
if bdIsLoaded(mdl), close_system(mdl, 0); end
if exist([mdl '.slx'], 'file'), delete([mdl '.slx']); end
new_system(mdl); open_system(mdl);

% P taban calisma alaninda yoksa varsayilanla olustur (derleme icin)
if ~evalin('base', 'exist(''P'',''var'')')
    assignin('base', 'P', pan_parametreler());
end

% ---------------- Bloklar ----------------
% Hedef
B(mdl,'Rampa','simulink/Sources/Ramp',[30 40 60 70], 'slope','P.ramp_rate','start','P.t0');
B(mdl,'Basamak','simulink/Sources/Step',[30 100 60 130], 'Time','P.t0','Before','0','After','P.step_amp');
B(mdl,'HedefTopla','simulink/Math Operations/Sum',[100 60 120 110], 'Inputs','++');

% Kamera + dis dongu (60 Hz)
B(mdl,'KamGurultu','simulink/Sources/Random Number',[150 160 180 190], ...
  'Mean','0','Variance','P.cam_sigma^2','Seed','P.seed+1','SampleTime','P.Ts_out');
B(mdl,'PikselAci','simulink/Math Operations/Sum',[210 60 230 160], 'Inputs','+-+');
B(mdl,'OlcumTopla','simulink/Math Operations/Sum',[270 60 290 110], 'Inputs','++');
B(mdl,'KameraTetik','simulink/Discrete/Zero-Order Hold',[320 70 350 100], 'SampleTime','P.Ts_out');
B(mdl,'ABprm','simulink/Sources/Constant',[320 130 470 150], ...
  'Value','[P.alpha; P.Ts_out; P.tau_pred; P.gate]');
B(mdl,'AlfaBeta','simulink/User-Defined Functions/MATLAB Function',[390 60 470 120]);
B(mdl,'IslemGecikmesi','simulink/Continuous/Transport Delay',[500 75 540 105], ...
  'DelayTime','P.tau_d','InitialOutput','0','BufferSize','8192');

% Ic dongu (1 kHz) + adim uretimi
B(mdl,'IcDonguOrnekle','simulink/Discrete/Zero-Order Hold',[580 70 610 100], 'SampleTime','P.Ts_in');
B(mdl,'ICprm','simulink/Sources/Constant',[580 170 760 190], 'Value', ...
  '[P.Ts_in; P.Kp; P.Kv; P.vmax; P.amax; P.jmax; P.ff; P.interp; 1/P.tau_c; P.tau_f; P.nd_enc]');
B(mdl,'IcDongu','simulink/User-Defined Functions/MATLAB Function',[650 60 740 150]);
B(mdl,'AdimPoz','simulink/Continuous/Integrator',[780 90 810 120], 'InitialCondition','0');
B(mdl,'Kayis_N','simulink/Math Operations/Gain',[840 90 870 120], 'Gain','P.N');
B(mdl,'MikroAdim','simulink/Discontinuities/Quantizer',[900 90 930 120], 'QuantizationInterval','P.qmu');

% Mekanik
B(mdl,'MEKprm','simulink/Sources/Constant',[960 170 1160 190], 'Value', ...
  '[P.N; P.Nr; P.Jm; P.JL; P.Tpk; P.ktheta; P.ctheta; P.bm; P.bL; P.Tc; P.w_eps]');
B(mdl,'Mekanik','simulink/User-Defined Functions/MATLAB Function',[980 60 1070 150]);
B(mdl,'Durum','simulink/Continuous/Integrator',[1100 90 1130 120], 'InitialCondition','zeros(4,1)');
B(mdl,'DurumAyir','simulink/Signal Routing/Demux',[1170 60 1175 150], 'Outputs','4');

% Enkoder AS5600
B(mdl,'EnkGecikme','simulink/Continuous/Transport Delay',[1220 250 1260 280], ...
  'DelayTime','P.enc_delay','InitialOutput','0','BufferSize','1024');
B(mdl,'EnkNoise','simulink/Sources/Random Number',[1220 310 1250 340], ...
  'Mean','0','Variance','P.enc_sigma^2','Seed','P.seed','SampleTime','P.Ts_in');
B(mdl,'EnkGurultu','simulink/Math Operations/Sum',[1290 260 1310 310], 'Inputs','++');
B(mdl,'Enk12bit','simulink/Discontinuities/Quantizer',[1340 270 1370 300], 'QuantizationInterval','P.qenc');
B(mdl,'EnkOrnekle','simulink/Discrete/Zero-Order Hold',[1400 270 1430 300], 'SampleTime','P.Ts_in');

% Kayit (1 kHz)
kayit = {'log_tgt',[150 420 210 440]; 'log_x',[1250 420 1310 440]; 'log_thc',[960 420 1020 440]; ...
         'log_ud',[560 420 620 440]; 'log_enc',[1460 420 1520 440]; 'log_z',[360 420 420 440]};
for i = 1:size(kayit,1)
    B(mdl, kayit{i,1}, 'simulink/Sinks/To Workspace', kayit{i,2}, ...
      'VariableName', kayit{i,1}(5:end), 'SaveFormat','Timeseries', 'SampleTime','P.Ts_in');
end

% ---------------- MATLAB Function kodlari ----------------
kodYaz(mdl, 'AlfaBeta', strjoin({
'function y = alfa_beta(z, prm)'
'% 60 Hz alfa-beta suzgeci + tau_pred kadar ileri tasima. y = [psi_komut; omega_hat]'
'persistent p w ilk'
'if isempty(ilk), p = 0; w = 0; ilk = true; end'
'alpha = prm(1); dt = prm(2); tau = prm(3); kapi = prm(4);'
'beta = alpha^2/(2 - alpha);'
'if ilk'
'    p = z; w = 0; ilk = false;'
'else'
'    pe = p + w*dt;  r = z - pe;'
'    if abs(r) > kapi'
'        p = z;                   % yenilik kapisi: konumu yeniden yakala, hizi koru'
'    else'
'        p = pe + alpha*r;  w = w + beta/dt*r;'
'    end'
'end'
'y = [p + w*tau; w];'
}, newline));

kodYaz(mdl, 'IcDongu', strjoin({
'function vstep = ic_dongu(u, enc, prm)'
'% 1 kHz: jerk-sinirli profil ureteci + enkoderden yavas duzeltme.'
'% Cikis: adim hizi (cikis ekseni) [rad/s]; adim ureteci bunu surekli integre eder.'
'persistent pp vp ap prev tupd ef phist k'
'if isempty(k)'
'    pp = 0; vp = 0; ap = 0; prev = 0; tupd = 0; ef = 0; phist = zeros(8,1); k = 0;'
'end'
'Ts = prm(1); Kp = prm(2); Kv = prm(3); vmax = prm(4); amax = prm(5); jmax = prm(6);'
'ff = prm(7); interp = prm(8); Kc = prm(9); tauf = prm(10); nd = prm(11);'
't = k*Ts;  k = k + 1;'
'cmd = u(1);  w = u(2);'
'if cmd ~= prev, prev = cmd; tupd = t; end'
'hedef = cmd + interp*w*(t - tupd);             % 60 Hz komutun ara degerlenmesi'
'vdes = min(max(ff*w + Kp*(hedef - pp), -vmax), vmax);'
'ades = min(max(Kv*(vdes - vp), -amax), amax);'
'da   = min(max(ades - ap, -jmax*Ts), jmax*Ts); % jerk siniri'
'ap = ap + da;  vp = vp + ap*Ts;  pp = pp + vp*Ts;'
'phist = [pp; phist(1:7)];'
'eraw = phist(nd+1) - enc;                      % enkoder gecikmesi kadar geciktirilmis profil'
'if tauf > 0'
'    ef = ef + Ts/(tauf + Ts)*(eraw - ef);'
'else'
'    ef = eraw;'
'end'
'vstep = vp + Kc*ef;'
}, newline));

kodYaz(mdl, 'Mekanik', strjoin({
'function dx = mekanik(x, thc, prm)'
'% x = [theta_m; omega_m; theta_L; omega_L]  (motor mili / cikis ekseni)'
'N = prm(1); Nr = prm(2); Jm = prm(3); JL = prm(4); Tpk = prm(5);'
'kth = prm(6); cth = prm(7); bm = prm(8); bL = prm(9); Tc = prm(10); weps = prm(11);'
'Tem = Tpk*sin(Nr*(thc - x(1)));                          % mikroadim tork-aci egrisi'
'Tb  = kth*(x(1)/N - x(3)) + cth*(x(2)/N - x(4));          % kayis burulma torku (cikis)'
'dx = [x(2);'
'      (Tem - bm*x(2) - Tb/N)/Jm;'
'      x(4);'
'      (Tb - bL*x(4) - Tc*tanh(x(4)/weps))/JL];'
}, newline));

% ---------------- Baglantilar ----------------
L(mdl,'Rampa/1','HedefTopla/1');  L(mdl,'Basamak/1','HedefTopla/2');
L(mdl,'HedefTopla/1','PikselAci/1');
L(mdl,'DurumAyir/3','PikselAci/2');
L(mdl,'KamGurultu/1','PikselAci/3');
L(mdl,'PikselAci/1','OlcumTopla/1');
L(mdl,'Enk12bit/1','OlcumTopla/2');          % tetik anindaki enkoder acisi
L(mdl,'OlcumTopla/1','KameraTetik/1');
L(mdl,'KameraTetik/1','AlfaBeta/1');  L(mdl,'ABprm/1','AlfaBeta/2');
L(mdl,'AlfaBeta/1','IslemGecikmesi/1');
L(mdl,'IslemGecikmesi/1','IcDonguOrnekle/1');
L(mdl,'IcDonguOrnekle/1','IcDongu/1');
L(mdl,'EnkOrnekle/1','IcDongu/2');    L(mdl,'ICprm/1','IcDongu/3');
L(mdl,'IcDongu/1','AdimPoz/1');  L(mdl,'AdimPoz/1','Kayis_N/1');  L(mdl,'Kayis_N/1','MikroAdim/1');
L(mdl,'Durum/1','Mekanik/1');  L(mdl,'MikroAdim/1','Mekanik/2');  L(mdl,'MEKprm/1','Mekanik/3');
L(mdl,'Mekanik/1','Durum/1');  L(mdl,'Durum/1','DurumAyir/1');
L(mdl,'DurumAyir/3','EnkGecikme/1');
L(mdl,'EnkGecikme/1','EnkGurultu/1');  L(mdl,'EnkNoise/1','EnkGurultu/2');
L(mdl,'EnkGurultu/1','Enk12bit/1');    L(mdl,'Enk12bit/1','EnkOrnekle/1');
% kayit
L(mdl,'HedefTopla/1','log_tgt/1');  L(mdl,'Durum/1','log_x/1');  L(mdl,'MikroAdim/1','log_thc/1');
L(mdl,'IslemGecikmesi/1','log_ud/1');  L(mdl,'EnkOrnekle/1','log_enc/1');  L(mdl,'KameraTetik/1','log_z/1');
% kullanilmayan demux cikislari
for k = [1 2 4]
    tn = sprintf('Term%d',k);
    B(mdl, tn, 'simulink/Sinks/Terminator', [1210 40+30*k 1225 55+30*k]);
    L(mdl, sprintf('DurumAyir/%d',k), [tn '/1']);
end

% ---------------- Cozucu ----------------
set_param(mdl, 'SolverType','Fixed-step');
set_param(mdl, 'Solver','ode4', 'FixedStep','P.h', 'StopTime','P.Tend', ...
    'SolverMode','SingleTasking', 'ReturnWorkspaceOutputs','on', ...
    'SaveTime','off', 'SaveOutput','off', 'SaveState','off', ...
    'AlgebraicLoopMsg','error');

% ---------------- Alt sistemlere grupla (rapor ekran goruntusu icin) ----------------
gruplar = {
  'Hedef',                        {'Rampa','Basamak','HedefTopla'}
  'Kamera ve Dış Döngü (60 Hz)',  {'KamGurultu','PikselAci','OlcumTopla','KameraTetik','ABprm','AlfaBeta','IslemGecikmesi'}
  'İç Döngü ve Adım Üretimi (1 kHz)', {'IcDonguOrnekle','ICprm','IcDongu','AdimPoz','Kayis_N','MikroAdim'}
  'Mekanik (Motor-Kayış-Yük)',    {'MEKprm','Mekanik','Durum','DurumAyir','Term1','Term2','Term4'}
  'Enkoder AS5600',               {'EnkGecikme','EnkNoise','EnkGurultu','Enk12bit','EnkOrnekle'}
};
try
    for g = 1:size(gruplar,1)
        once = find_system(mdl,'SearchDepth',1,'BlockType','SubSystem');
        h = cellfun(@(n) get_param([mdl '/' n],'Handle'), gruplar{g,2});
        Simulink.BlockDiagram.createSubsystem(h);
        sonra = find_system(mdl,'SearchDepth',1,'BlockType','SubSystem');
        yeni = setdiff(sonra, once);
        set_param(yeni{1}, 'Name', gruplar{g,1});
    end
    Simulink.BlockDiagram.arrangeSystem(mdl);
catch ME
    warning('Gruplama atlandi (model duz halde calisir): %s', ME.message);
end

save_system(mdl);
fprintf('%s.slx olusturuldu. Derleme testi: set_param(''%s'',''SimulationCommand'',''update'')\n', mdl, mdl);
set_param(mdl,'SimulationCommand','update');
end

% ================= yardimcilar =================
function B(mdl, ad, lib, pos, varargin)
add_block(lib, [mdl '/' ad], 'Position', pos, varargin{:});
end

function L(mdl, kaynak, hedef)
add_line(mdl, kaynak, hedef, 'autorouting', 'on');
end

function kodYaz(mdl, ad, kod)
rt = sfroot;
ch = rt.find('-isa','Stateflow.EMChart','Path',[mdl '/' ad]);
ch.Script = kod;
end
