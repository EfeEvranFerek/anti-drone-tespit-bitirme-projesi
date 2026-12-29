function svanstrom_etiket_aktar(klasor, cikti)
% Svanström Video_V/*_LABELS.mat (groundTruth) -> tek CSV: video,kare,sinif,x,y,w,h (piksel, 1 tabanlı kare).
% Kullanım: matlab -batch "svanstrom_etiket_aktar('.../Video_V','.../svanstrom_V_etiket.csv')"
dosyalar = dir(fullfile(klasor, '*_LABELS.mat'));
f = fopen(cikti, 'w');
fprintf(f, 'video,kare,sinif,x,y,w,h\n');
for i = 1:numel(dosyalar)
    s = load(fullfile(klasor, dosyalar(i).name));
    alan = fieldnames(s);
    gt = s.(alan{1});
    ld = gt.LabelData;                       % timetable, satır = kare
    if istimetable(ld), ld = timetable2table(ld, 'ConvertRowTimes', false); end
    video = erase(dosyalar(i).name, '_LABELS.mat');
    siniflar = ld.Properties.VariableNames;
    for k = 1:height(ld)
        for c = 1:numel(siniflar)
            b = ld{k, c};
            if iscell(b), b = b{1}; end
            if isstruct(b), b = vertcat(b.Position); end
            for j = 1:size(b, 1)
                if numel(b(j, :)) == 4
                    fprintf(f, '%s,%d,%s,%.2f,%.2f,%.2f,%.2f\n', video, k, siniflar{c}, b(j, :));
                end
            end
        end
    end
    fprintf('%d/%d %s: %d kare\n', i, numel(dosyalar), video, height(ld));
end
fclose(f);
end
