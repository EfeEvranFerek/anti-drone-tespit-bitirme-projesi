function sekil_bicimle(h)
% SEKIL_BICIMLE  Rapor bicimi: 15 cm genislik, Times New Roman, ondalik virgul.
set(h,'Color','w','Units','centimeters'); p = get(h,'Position');
n = numel(findobj(h,'Type','axes'));
set(h,'Position',[2 2 15 8.5 + 4*(n>1)]);
try, theme(h,'light'); catch, end
ax = findobj(h,'Type','axes');
set(ax,'FontName','Times New Roman','FontSize',10);
set(findobj(h,'Type','legend'),'FontName','Times New Roman','FontSize',8);
set(findobj(h,'Type','line'),'LineWidth',1.1);
drawnow;
for a = ax(:)'
    for e = [a.XAxis; a.YAxis]'
        if strcmp(get(e,'Scale'),'linear')
            e.TickValues = e.TickValues;                    % isaretleri sabitle
            e.TickLabels = strrep(compose('%g', e.TickValues(:)), '.', ',');
        end
    end
end
drawnow;
end
